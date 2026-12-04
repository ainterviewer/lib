import asyncio
import json
import logging
import re
import time
from datetime import UTC, datetime
from typing import Any, NoReturn, Self
from uuid import UUID

from jinja2 import BaseLoader, ChoiceLoader, DictLoader, PackageLoader
from pydantic import UUID4

from ainterviewer.agents import (
    ClassificationAgent,
    GuideAgent,
    HistoryAgent,
    ProbingAgent,
    ReformulationAgent,
    SecurityAgent,
    VisualAgent,
)
from ainterviewer.agents.config import AgentConfigs
from ainterviewer.agents.probing_agent import SuggestedProbe
from ainterviewer.agents.reformulation_agent import ReformulationReason
from ainterviewer.agents.security_policy import TriggeredDecision
from ainterviewer.agents.types import ProbingStrategy
from ainterviewer.embedding import (
    DEFAULT_POLICY,
    ChunkPolicy,
    EmbeddingChunk,
    interview_chunk,
    message_chunk,
    qa_pair_chunk,
    section_chunk,
)
from ainterviewer.events import (
    ChunkEmitted,
    GuideUpdated,
    Init,
    InputKind,
    InputRequested,
    InterviewEnded,
    MessageEmitted,
    Progress,
    SecurityOverrideAnswer,
    TaskRecorded,
    UserMessage,
    UserMessageRecorded,
)
from ainterviewer.exceptions import (
    EmptyReplyError,
    EndInterviewCondition,
    ModelUnavailable,
    SkipProbesCondition,
    SkipQuestionCondition,
    SkipQuestionException,
    SkipSectionCondition,
    UnexpectedInput,
)
from ainterviewer.interfaces import EngineHost
from ainterviewer.interview_guides import (
    ConditionBlock,
    Image,
    InterviewGuide,
    InterviewMessage,
    Question,
    TimedMessage,
    fill_variables_in_message,
)
from ainterviewer.interview_guides.conditions import (
    Answer,
    Condition,
    ConditionEvaluator,
    raise_condition,
    strongest_action,
)
from ainterviewer.interview_guides.history import (
    HistoryMessage,
    HistoryRecord,
    ImageHistory,
    InterviewHistory,
    Turn,
)
from ainterviewer.interview_guides.references import QuestionIndex
from ainterviewer.interview_guides.sections import QuestionSection
from ainterviewer.interview_guides.survey_items import (
    CheckboxItem,
    SurveyItem,
    split_checkbox_answer,
)
from ainterviewer.interview_guides.types import (
    ConditionAction,
    ConditionEnding,
    ConditionTrigger,
    ProbingContext,
    SecurityAction,
    SecurityIntervention,
    SecurityOverride,
)
from ainterviewer.lpm.types import CustomToken
from ainterviewer.types import (
    InterviewEndReason,
    LanguageCode,
    MessageRole,
    MessageType,
)
from ainterviewer.utils import all_at_once

logger = logging.getLogger(__name__)


def _normalized(text: str) -> str:
    """Text compared for being the same probe: case, surrounding whitespace
    and trailing punctuation aside."""
    return text.strip().rstrip("?!.").strip().casefold()


class AInterviewer:
    def __init__(
        self,
        host: EngineHost,
        interview_guide: InterviewGuide,
        agent_configs: AgentConfigs,
        project_id: UUID4,
        interview_id: UUID4,
        previous_time_spent: int = 0,
        template_loader: BaseLoader | None = None,
        language: LanguageCode = "EN",
        referable_values: dict[str, Any] | None = None,
        chunk_policy: ChunkPolicy = DEFAULT_POLICY,
    ):
        self.interview_started = datetime.now(UTC)

        self.previous_time_spent: int = previous_time_spent

        # The guide's timed messages already stored, by id: filled from the
        # stored history on resume, so none is sent twice. Kept here rather
        # than by removing them from the guide, which is saved back to the
        # database whenever a section or question is generated.
        self.sent_timed_messages: set[UUID] = set()

        self.host: EngineHost = host

        self.probing_strategies: set[ProbingStrategy] = agent_configs.probing.strategies

        # NOTE:
        # Cuts every assistant message after its first question mark: a guard
        # from when models ignored the instruction to ask one question at a
        # time. No consumer turned it on, so it is no longer a parameter; kept
        # off until a benchmark shows whether current models still need it.
        self.one_question: bool = False

        self.interview_guide: InterviewGuide = interview_guide

        self.interview_history: InterviewHistory = InterviewHistory()

        self.language: LanguageCode = language
        self.translation = language if language != "EN" else None

        # Decides which text is embeddable and how it is rendered. Whatever a
        # consumer passes here must be the same policy its backfill uses, or the
        # two paths produce different text for the same chunk.
        self.chunk_policy: ChunkPolicy = chunk_policy

        self.project_id: UUID4 = project_id
        self.interview_id: UUID4 = interview_id

        self.referable_values = (referable_values or {}) | {
            "project_id": project_id,
            "interview_id": interview_id,
        }

        self.resume_from_history: bool = False

        self._evaluated_conditions: dict[QuestionIndex, str] = {}

        # An assessment of the latest answer, running alongside whatever is
        # generated next.
        self._security_check: asyncio.Task[TriggeredDecision | None] | None = None
        # The intervention's own message takes the place of the outro.
        self.ended_by_security_check: bool = False
        # Set when a resumed interview has to move on to the next section.
        self.skip_resumed_section: bool = False

        self.probing_agent: ProbingAgent = ProbingAgent(
            interview_framing=interview_guide.framing,
            few_shot_examples=agent_configs.probing.few_shot_examples,
            prompt_slots=agent_configs.probing.prompt_slots,
            template_loader=template_loader,
            model=agent_configs.probing.model,
            language=language,
            chat_kwargs=agent_configs.probing.chat_kwargs,
        )

        self.guide_agent: GuideAgent = GuideAgent(
            template_loader=template_loader,
            model=agent_configs.guide.model,
            language=language,
            chat_kwargs=agent_configs.guide.chat_kwargs,
        )

        self.history_agent: HistoryAgent = HistoryAgent(
            template_loader=template_loader,
            model=agent_configs.history.model,
            language=language,
            chat_kwargs=agent_configs.history.chat_kwargs,
        )

        self.classification_agent: ClassificationAgent = ClassificationAgent(
            template_loader=template_loader,
            model=agent_configs.classification.model,
            language=language,
            chat_kwargs=agent_configs.classification.chat_kwargs,
        )

        self.condition_evaluator = ConditionEvaluator(
            classifier=self.classification_agent
        )

        self.reformulation_agent: ReformulationAgent = ReformulationAgent(
            template_loader=template_loader,
            model=agent_configs.reformulation.model,
            language=language,
            chat_kwargs=agent_configs.reformulation.chat_kwargs,
        )

        if agent_configs.security.include:
            self.security_agent: SecurityAgent | None = SecurityAgent(
                policy=agent_configs.security.policy,
                template_loader=template_loader,
                model=agent_configs.security.model,
                language=language,
                chat_kwargs=agent_configs.security.chat_kwargs,
            )
        else:
            self.security_agent = None

        if agent_configs.visual.include:
            self.visual_agent: VisualAgent = VisualAgent(
                template_loader=template_loader,
                model=agent_configs.visual.model,
                language=language,
            )

    @classmethod
    def from_init(cls, host: EngineHost, init: Init) -> Self:
        """The interviewer for the session `init` describes."""
        return cls(
            host=host,
            interview_guide=init.guide,
            agent_configs=init.agent_configs,
            project_id=init.project_id,
            interview_id=init.interview_id,
            previous_time_spent=init.previous_time_spent,
            template_loader=ChoiceLoader(
                [
                    DictLoader(init.prompt_overrides),
                    PackageLoader("ainterviewer.agents.prompts.templates", "EN"),
                ]
            ),
            language=init.language,
            referable_values=init.referable_values,
        )

    @property
    def time_spent(self) -> int:
        """Seconds spent in this session; the backend adds it to the total."""
        return int((datetime.now(UTC) - self.interview_started).total_seconds())

    async def _emit_chunk(self, chunk: EmbeddingChunk | None) -> None:
        """Hand a chunk to the host, if there is one.

        Never raises: this sits on the interview's critical path, and an
        unreachable embedding backend must cost the respondent nothing. What is
        dropped here is recoverable by re-deriving the chunks from the stored
        messages later, which is the reason the chunk rules live in
        `ainterviewer.embedding` rather than in either caller.
        """
        if chunk is None:
            return

        try:
            await self.host.emit(ChunkEmitted(chunk=chunk))
        except Exception:
            logger.warning(
                "Failed to emit %s embedding chunk for interview %s",
                chunk.kind,
                self.interview_id,
                exc_info=True,
            )

    async def _emit_section(self) -> None:
        """Emit the section the interview is leaving, however it leaves it:
        finished, skipped, or ended early."""
        if not self.interview_history.sections:
            return

        section_index = self.interview_history.current_section_index

        await self._emit_chunk(
            section_chunk(
                self.interview_history[section_index],
                project_id=self.project_id,
                interview_id=self.interview_id,
                section_index=section_index,
                language=self.language,
                policy=self.chunk_policy,
            )
        )

    async def _emit_qa_pair(self) -> None:
        """Emit the question group the interview just finished with."""
        section_index = self.interview_history.current_section_index
        question_index = self.interview_history.current_question_index

        if question_index is None:
            return

        try:
            question = self.interview_history.current_question
        except IndexError:
            return

        await self._emit_chunk(
            qa_pair_chunk(
                question,
                project_id=self.project_id,
                interview_id=self.interview_id,
                section=section_index,
                main_question=question_index,
                language=self.language,
                policy=self.chunk_policy,
            )
        )

    async def receive_data(self, can_skip: bool = True) -> str:
        # The host cannot work out what kind of answer it is receiving -- the
        # respondent's client submits a closed answer in the same frame as free
        # text -- so the kind is declared here, from the turn the answer lands
        # on.
        turn = self.interview_history.current_turn
        expects = (
            InputKind.SURVEY_ITEM
            if turn is not None and turn.survey_item is not None
            else InputKind.FREE_TEXT
        )

        # Read before the answer is added to the history, which advances them.
        message_id = self.interview_history.current_message_id + 1
        section = self.interview_history.current_section_index
        main_question = self.interview_history.current_question_index
        sub_question = self.interview_history.current_probe_index

        section_id, question_id = self.interview_guide.ids_at(section, main_question)

        while True:
            answer = await self.next_input(
                InputRequested(message_id=message_id, expects=expects), UserMessage
            )

            # The client offers no Skip for a question that cannot be skipped,
            # so one arriving anyway is a stale or tampered client. Dropped
            # before it is stored: the question is still waiting on an answer.
            if can_skip or not answer.skip:
                break

            logger.warning(
                "Ignored a skip of a question that cannot be skipped in interview %s",
                self.interview_id,
            )

        # A skip is recorded as the control token, which is how stored
        # interviews have always marked a skipped question.
        text = CustomToken.skip_question if answer.skip else answer.content
        message_type = (
            MessageType.SURVEY_ITEM
            if expects == InputKind.SURVEY_ITEM
            else answer.message_type
        )

        processed_text = await self.preprocess_answer(text)

        await self.host.emit(
            UserMessageRecorded(
                message_id=message_id,
                content=processed_text,
                message_type=message_type,
                section=section,
                main_question=main_question,
                sub_question=sub_question,
                section_id=section_id,
                question_id=question_id,
            )
        )

        self.interview_history.add_answer(HistoryMessage(message=processed_text))

        await self._emit_chunk(
            message_chunk(
                project_id=self.project_id,
                interview_id=self.interview_id,
                message_id=message_id,
                content=processed_text,
                role=MessageRole.USER,
                message_type=message_type,
                language=self.language,
                section=section,
                main_question=main_question,
                sub_question=sub_question,
                policy=self.chunk_policy,
            )
        )

        return processed_text

    async def next_input[T: UserMessage | SecurityOverrideAnswer](
        self, request: InputRequested, expected: type[T]
    ) -> T:
        """Puts `request` to the respondent and returns their answer, which
        must be of the `expected` kind and answer this request."""
        answer = await self.host.next_input(request)

        if not isinstance(answer, expected):
            raise UnexpectedInput(
                f"Expected {expected.__name__} for {request.expects}, "
                f"got {type(answer).__name__}"
            )
        if answer.message_id != request.message_id:
            raise UnexpectedInput(
                f"Answer to message {answer.message_id}, "
                f"expected one to {request.message_id}"
            )

        return answer

    async def send_data(
        self,
        text: str,
        can_answer: bool = True,
        can_skip: bool = True,
        include_in_history: bool = True,
        survey_item: SurveyItem | None = None,
        image: Image | list[Image] | None = None,
        with_interview_structure: bool = True,
        user_image: bool = False,
        questions_asked: int | None = None,
        is_introduction: bool = False,
        outro: bool = False,
        question_id: UUID | None = None,
        security_intervention: SecurityIntervention | None = None,
    ) -> None:
        """Emits a message; the host stores it and shows it."""
        await self.host.emit(
            self.message_event(
                text,
                can_answer=can_answer,
                can_skip=can_skip,
                include_in_history=include_in_history,
                survey_item=survey_item,
                image=image,
                with_interview_structure=with_interview_structure,
                user_image=user_image,
                questions_asked=questions_asked,
                is_introduction=is_introduction,
                outro=outro,
                question_id=question_id,
                security_intervention=security_intervention,
            )
        )

    def message_event(
        self,
        text: str,
        can_answer: bool = True,
        can_skip: bool = True,
        include_in_history: bool = True,
        survey_item: SurveyItem | None = None,
        image: Image | list[Image] | None = None,
        with_interview_structure: bool = True,
        user_image: bool = False,
        questions_asked: int | None = None,
        is_introduction: bool = False,
        outro: bool = False,
        timed_message_id: UUID | None = None,
        as_modal: bool = False,
        question_id: UUID | None = None,
        security_intervention: SecurityIntervention | None = None,
        suggested_probe: str | None = None,
    ) -> MessageEmitted:
        """The event for a message sent at the point the interview has reached.

        Synchronous, and taking its id from the history, so that several
        messages can be built one after another and emitted back to back:
        see `ask_question`.
        """
        section, main_question, sub_question = (
            (
                self.interview_history.current_section_index,
                self.interview_history.current_question_index,
                self.interview_history.current_probe_index,
            )
            if with_interview_structure
            else (None, None, None)
        )
        section_id, place_question_id = self.interview_guide.ids_at(
            section, main_question
        )
        return MessageEmitted(
            message_id=self.interview_history.current_message_id,
            content=text,
            message_type=MessageType.TEXT
            if not survey_item
            else MessageType.SURVEY_ITEM,
            can_answer=can_answer,
            include_in_history=include_in_history,
            survey_item=survey_item,
            image=image,
            section=section,
            main_question=main_question,
            sub_question=sub_question,
            section_id=section_id,
            # The question being asked, where the caller names it: the same
            # id the client is sent. Otherwise whatever stands at the place.
            question_id=(question_id or place_question_id)
            if main_question is not None
            else None,
            is_introduction=is_introduction,
            outro=outro,
            timed_message_id=timed_message_id,
            as_modal=as_modal,
            can_skip=can_skip,
            security_intervention=security_intervention,
            suggested_probe=suggested_probe,
            progress=self.calculate_progress(questions_asked)
            if questions_asked
            else None,
            is_probe=bool(self.interview_history.current_probe_index),
            user_image=user_image,
        )

    async def emit_messages(self, *messages: MessageEmitted) -> None:
        """Emits `messages` back to back, with nothing else awaited in between.

        The host stores each message as it arrives, so messages that only make
        sense together -- timed messages and the question they go out with --
        must reach it together: a session that stopped between them would leave
        a resume unable to tell which question or probe was next. Pacing them
        for the respondent to read is the client's.
        """
        for message in messages:
            await self.host.emit(message)

    async def send_progress(
        self,
        questions_asked: int | None,
        finished: bool = False,
    ):
        if questions_asked is not None:
            progress = self.calculate_progress(questions_asked)
        elif finished:
            progress = 100
        else:
            raise ValueError(
                "Must either provide questions_asked or set finished to True"
            )

        await self.host.emit(Progress(progress=progress))

    def calculate_progress(self, questions_asked: int):
        return questions_asked / self.interview_guide.n_total_questions * 100

    async def interview(self, interview_history: list[HistoryRecord] | None = None):
        """Main entry point: runs the interview, or resumes it from
        `interview_history`, until it ends or fails."""
        try:
            await self._interview(interview_history)
        finally:
            # A check still running when the interview stops -- it failed, or
            # the respondent left mid-answer -- has nobody left to act on its
            # decision, and its error would go unretrieved.
            self.cancel_security_check()

    async def _interview(self, interview_history: list[HistoryRecord] | None):

        if not interview_history and (intro := self.interview_guide.introduction):
            await self.handle_intro(intro)

        end_reason = InterviewEndReason.FINISHED
        # Whether the guide's outro closes the interview, unless a message has.
        with_outro = True
        try:
            if interview_history:
                # Inside the try, as resuming may act on a security intervention.
                await self.process_history(interview_history)

            await self.handle_sections()

            # One that fell due during the last answer has no question left to
            # go out with.
            await self.emit_messages(
                *self.timed_message_events(await self.due_timed_messages())
            )
        except EndInterviewCondition as ended:
            end_reason = (
                InterviewEndReason.SECURITY
                if self.ended_by_security_check
                else InterviewEndReason.CONDITION
            )
            # Raised by a condition that ends the interview, e.g. missing
            # consent, or by the security check.
            await self._emit_section()

            match ended.ending:
                # The security check ends with its intervention, too.
                case ConditionEnding.NONE:
                    with_outro = False
                case ConditionEnding.MESSAGE if ended.message:
                    await self.send_outro(ended.message)
                case _:
                    pass

        if (
            with_outro
            and self.interview_history.outro is None
            and (outro := self.interview_guide.outro)
        ):
            await asyncio.sleep(2)
            await self.send_outro(
                outro.message if isinstance(outro, InterviewMessage) else outro
            )

        await self.send_progress(None, finished=True)

        self.interview_history.is_finished = True

        await self._emit_chunk(
            interview_chunk(
                self.interview_history,
                project_id=self.project_id,
                interview_id=self.interview_id,
                language=self.language,
                policy=self.chunk_policy,
            )
        )

        await self.host.emit(InterviewEnded(reason=end_reason))

    async def send_outro(self, text: str) -> None:
        """Close the interview with `text`, its variables filled in: the last
        message, which takes no answer."""
        message = await self.preprocess_message(
            fill_variables_in_message(text=text, referable_values=self.referable_values)
        )
        self.interview_history.outro = HistoryMessage(message=message)
        await self.send_data(
            message,
            with_interview_structure=False,
            can_answer=False,
            outro=True,
        )

    async def process_history(self, interview_history: list[HistoryRecord]):
        # FIXME:
        # - Fix image replay
        # If an image has failed being send, the primer might be the last
        # message and the interview stuck.

        message = self.interview_history.process_history(
            interview_history, self.interview_guide
        )

        self.sent_timed_messages |= {
            row.timed_message_id
            for row in interview_history
            if row.timed_message_id is not None
        }

        if not message:
            raise ValueError("No messages in interview history")

        if message.is_introduction:
            return

        # Clamped: a timed message can be all there is before the first question.
        await self.send_progress(
            questions_asked=max(self.interview_history.n_questions - 1, 0)
        )

        intervention = self.last_security_intervention(interview_history)

        if intervention is None and self.is_settled(message):
            # Nothing is owed on the message the history stopped at, so the
            # interview goes on with the question after it. A timed message
            # can come before the first section has been entered, and then
            # there is nothing to resume within.
            self.resume_from_history = bool(self.interview_history.sections)
            return

        if intervention is not None:
            # Sent outside the interview structure, so the question it
            # interrupted is the last one in the history.
            section_index = self.interview_history.current_section_index
            question_index = self.interview_history.current_question_index
            if question_index is None:
                raise ValueError("Security intervention before any question")
        else:
            section_index = message.section
            question_index = message.main_question

        last_section = self.interview_guide.question_sections[section_index]
        last_question = last_section.questions[question_index]

        try:
            if intervention is not None:
                security_intervention, override = intervention

                if override is None:
                    override = (
                        await self.receive_security_override()
                        if security_intervention.respondent_override
                        else SecurityOverride.ACCEPT
                    )

                if override == SecurityOverride.ACCEPT:
                    self.apply_security_action(security_intervention.action)

            elif message.role == MessageRole.ASSISTANT and message.can_answer:
                answer = await self.receive_data(can_skip=last_question.can_skip)

                if answer == CustomToken.skip_question:
                    raise SkipQuestionException

                if last_question.survey_item is None:
                    self.start_security_check(last_question, last_section.description)

            carrier = (section_index, question_index)

            await self.finish_question(
                last_question,
                last_section.description,
                carrier=carrier,
                probe=await self.probes_survive_resume(last_question, carrier),
            )

            self.resume_from_history = True
        except SkipProbesCondition:
            self.resume_from_history = True
        except SkipSectionCondition:
            self.resume_from_history = True
            self.skip_resumed_section = True
        except SkipQuestionCondition:
            # Only raised by a rule on the question's own answer, in
            # `finish_question`, so the question has been asked and is in the
            # history already: skipping it now just means no probes.
            self.resume_from_history = True
        except SkipQuestionException:
            # The respondent skipped the question the history stopped at, so
            # the interview goes on after it -- not from the top of its section.
            self.resume_from_history = True
        finally:
            self.cancel_security_check()

    async def probes_survive_resume(
        self, question: Question, carrier: QuestionIndex
    ) -> bool:
        """Whether a resumed question may still be probed.

        A skip_probes rule checked before the question was asked leaves no
        trace in the stored messages -- `handle_question` keeps its outcome in a
        local -- so a resumed interview checks it again. Only the outcome
        skip_probes can have had and still let the question be asked; rules
        with any other action had not fired, or the question would not be in
        the history. Once probing began, the rule had not fired either.
        """
        skip_probes = [
            condition
            for condition in self.conditions_before(question, carrier)
            if condition.action == ConditionAction.SKIP_PROBES
        ]

        if not skip_probes or self.interview_history.current_probe_index != 0:
            return True

        try:
            await self.check_conditions(skip_probes, carrier=carrier)
        except SkipProbesCondition:
            return False

        return True

    @staticmethod
    def is_settled(message: HistoryRecord) -> bool:
        """True when the stored message the history stopped at needs neither
        an answer nor probes, as `handle_question` would have moved on from it:

        - a timed message, sent outside the interview structure. Timed messages
          are stored together with the question or probe they precede, so a
          history only ends at one if it was stored before that was the case;
          moving on then loses the probes left, if a probe was next;
        - a question skipped by a condition, which was never shown;
        - a message that takes no answer;
        - the respondent's skip.
        """
        if message.section is None or message.main_question is None:
            return True

        if message.role == MessageRole.ASSISTANT:
            return message.skipped_by_condition or not message.can_answer

        return message.content == CustomToken.skip_question

    @staticmethod
    def should_probe(question: Question) -> bool:
        """Whether the guide asks for probes on this question at all; how many
        is up to `can_probe`. Either limit at 0 turns probing off."""
        if question.max_probes_n == 0 or question.max_probes_time == 0:
            return False
        return bool(question.max_probes_n or question.max_probes_time)

    @staticmethod
    def last_security_intervention(
        interview_history: list[HistoryRecord],
    ) -> tuple[SecurityIntervention, SecurityOverride | None] | None:
        """The security intervention the interview stopped at, if any, with the
        respondent's answer to it if they gave one."""
        last = interview_history[-1]

        if last.message_type == MessageType.SECURITY_OVERRIDE:
            intervention = interview_history[-2].security_intervention
            if intervention is None:
                raise ValueError("Security override answer without an intervention")
            return intervention, SecurityOverride(last.content)

        if last.security_intervention is not None:
            return last.security_intervention, None

        return None

    async def handle_intro(self, intro: str | InterviewMessage):
        if isinstance(intro, InterviewMessage):
            intro = intro.message

        intro = fill_variables_in_message(
            text=intro,
            referable_values=self.referable_values,
        )

        message = await self.preprocess_message(intro)

        self.interview_history.introduction = HistoryMessage(message=message)

        await self.send_data(
            message,
            can_answer=False,
            with_interview_structure=False,
            is_introduction=True,
        )

        # TODO: Make this configurable by the user, or set it dynamically
        # based on the length of the introduction message
        await asyncio.sleep(0.5)

    async def handle_skip_question_exception(self, question: Question):
        content = question.main_question
        survey_item = question.survey_item
        can_answer = question.can_answer
        include_in_history = not question.exclude_from_history
        image = question.image

        history_message = HistoryMessage(message=content, skipped_by_condition=True)

        self.interview_history.add_question(
            question_description=question.description,
            main_question=Turn(
                question=history_message,
                survey_item=question.survey_item,
            ),
            exclude_from_history=question.exclude_from_history,
            image=ImageHistory(
                primer=HistoryMessage(message=primer)
                if (primer := image.primer)
                else None,
                description=HistoryMessage(message=image.description),
            )
            if image
            else None,
        )

        section_id, _ = self.interview_guide.ids_at(
            self.interview_history.current_section_index, None
        )
        # Never shown, only recorded.
        await self.host.emit(
            MessageEmitted(
                message_id=self.interview_history.current_message_id,
                content=content,
                message_type=MessageType.TEXT
                if not survey_item
                else MessageType.SURVEY_ITEM,
                can_answer=can_answer,
                include_in_history=include_in_history,
                survey_item=survey_item,
                image=image,
                section=self.interview_history.current_section_index,
                main_question=self.interview_history.current_question_index,
                sub_question=self.interview_history.current_probe_index,
                section_id=section_id,
                skipped_by_condition=True,
                question_id=question.id,
            )
        )

    async def handle_sections(self):
        # NOTE:
        # The ranges are needed when the interview is resumed

        for section in self.interview_guide.question_sections[
            self.interview_history.current_section_index :
        ]:
            if self.resume_from_history and self.skip_resumed_section:
                self.resume_from_history = False
                self.skip_resumed_section = False
                # Left while resuming, so this is the last of it.
                await self._emit_section()
                continue

            if self.resume_from_history:
                initial_question_index = (
                    current_question_index + 1
                    if (
                        current_question_index
                        := self.interview_history.current_question_index
                    )
                    is not None
                    else 0
                )

                self.resume_from_history = False
            else:
                self.interview_history.add_section(section.description)
                initial_question_index = 0

            await self.handle_section(section, initial_question_index)

        for _ in range(self.interview_guide.ai_generated_sections):
            transcript = self.interview_history.get_transcript(with_descriptions=True)

            section = await self.guide_agent.generate_question_section(
                interview_transcript=transcript,
                interview_guide=self.interview_guide,
            )
            self.interview_guide.question_sections.append(section)
            self.interview_guide.ai_generated_sections -= 1

            await self.emit_guide()

            self.interview_history.add_section(section.description)
            await self.handle_section(section)

    async def emit_guide(self) -> None:
        # A copy, as the interview goes on changing its guide in place.
        await self.host.emit(
            GuideUpdated(guide=self.interview_guide.model_copy(deep=True))
        )

    async def handle_section(
        self, section: QuestionSection[Question], initial_question_index: int = 0
    ):
        try:
            for question_index, question in enumerate(
                section.questions[initial_question_index:], start=initial_question_index
            ):
                await self.handle_question(
                    question, section.description, question_index=question_index
                )

            for _ in range(section.ai_generated_questions.n):
                transcript = self.interview_history.get_transcript(
                    with_descriptions=True
                )

                question = await self.guide_agent.generate_main_question(
                    interview_transcript=transcript,
                    interview_guide=self.interview_guide,
                    section=section,
                    max_probes_n=section.ai_generated_questions.max_probes_n,
                    max_probes_time=section.ai_generated_questions.max_probes_time,
                )
                section.questions.append(question)
                section.ai_generated_questions.n -= 1

                await self.emit_guide()

                # Appended, so its index is the position it just took.
                await self.handle_question(
                    question,
                    section.description,
                    question_index=len(section.questions) - 1,
                )
        except SkipSectionCondition:
            # TODO: We need to handle this somehow in the interview history / database ...
            pass

        await self._emit_section()

    async def handle_question(
        self,
        question: Question,
        section_description: str,
        question_index: int,
    ):
        question_reformulated = False
        skip_probes = False
        # Which question the rule hangs off, as opposed to the ones it reads.
        # Only the guide records that, so it has to travel with the check or it
        # is lost by the time the evaluation is written down.
        carrier = (self.interview_history.current_section_index, question_index)
        # A rule on the question's own answer waits for that answer; every
        # other rule is checked before the question is asked.
        conditions_before = self.conditions_before(question, carrier)
        # Whether the question got past the rules checked before asking it. A
        # skip_question raised after that comes from a rule on its own answer,
        # once the question has been asked, and only ends it.
        asked = False

        try:
            if conditions_before:
                try:
                    await self.check_conditions(conditions_before, carrier=carrier)
                except SkipProbesCondition:
                    # Raised before the question is asked, so the question
                    # still is -- only its probes are skipped. Letting it
                    # escape would drop the question from the history and
                    # shift every later question's index there.
                    skip_probes = True

            asked = True

            # The first question of a section is asked as written; from the
            # second on, it may be reformulated if already answered.
            if (
                self.interview_history.current_question_index is not None
                and question.check_if_answered
                and await self.has_question_been_answered(question.main_question)
            ):
                question.main_question = await self.reformulate_question(
                    question=question,
                    section_description=section_description,
                    reason="already_answered",
                )
                question_reformulated = True

            if question.create_segue and not question_reformulated:
                question.main_question = await self.reformulate_question(
                    question=question,
                    section_description=section_description,
                    reason="segue",
                )

            if not question.check_if_answered and not question.create_segue:
                await asyncio.sleep(1)

            answer = await self.ask_question(question)

            if answer == CustomToken.skip_question:
                return
            elif answer is None:
                await asyncio.sleep(2.5)
                return

            if question.survey_item is None:
                self.start_security_check(question, section_description)

            await self.finish_question(
                question, section_description, carrier=carrier, probe=not skip_probes
            )

        except SkipProbesCondition:
            pass
        except SkipQuestionCondition:
            if not asked:
                await self.handle_skip_question_exception(question)
        except SkipQuestionException:
            pass
        finally:
            # Only left pending when something failed before it was resolved.
            self.cancel_security_check()

        # The question group is complete here -- main question, answer, and
        # every probe that followed -- which is the point at which it can be
        # embedded as one unit. Groups that were skipped by a condition, or
        # that drew no free-text answer, produce no chunk.
        await self._emit_qa_pair()

    async def preprocess_answer(self, message: str) -> str:
        # TODO: Add other preprocessing steps, including security measurements
        message = message.strip()

        return message

    async def preprocess_message(self, message: str) -> str:
        message = message.strip()

        if self.one_question:
            message = re.split(r"(?<=\?)", message)[0]

        return message

    async def ask_question(self, question: Question) -> str | None:
        """Asks the user a question and returns the answer, or None for a
        question that takes none."""

        question.main_question = fill_variables_in_message(
            text=question.main_question,
            referable_values=self.referable_values,
        )

        image = question.image
        # FIXME: Having and image and segue at the same time does not
        # currently perform very well.

        question_text = question.main_question

        if references := question.references:
            question_references = []

            # Extract the references from the history
            for reference in references:
                section_reference = self.interview_history[reference.question_index[0]]
                question_reference = section_reference[reference.question_index[1]]
                answer = question_reference.main_question.answer_text
                if not answer:
                    raise ValueError("Answer reference not found.")

                question_references.append(answer)

            question_text = question_text.format(*question_references)

        message = await self.preprocess_message(question_text)
        timed_messages = await self.due_timed_messages()

        # Built together and emitted back to back (`emit_messages`): the
        # timed messages must not reach the host without the question after
        # them.
        timed_events = self.timed_message_events(timed_messages)

        history_message = HistoryMessage(message=message)

        self.interview_history.add_question(
            question_description=question.description,
            main_question=Turn(
                question=history_message,
                survey_item=question.survey_item,
            ),
            exclude_from_history=question.exclude_from_history,
            image=ImageHistory(
                primer=HistoryMessage(message=primer)
                if (primer := image.primer)
                else None,
                description=HistoryMessage(message=image.description),
            )
            if image
            else None,
        )

        event = self.message_event(
            message,
            survey_item=question.survey_item,
            user_image=question.user_image,
            questions_asked=self.interview_history.n_questions - 1,
            can_answer=question.can_answer,
            can_skip=question.can_skip,
            include_in_history=not question.exclude_from_history,
            image=image,
            question_id=question.id if isinstance(question, Question) else None,
        )

        await self.emit_messages(*timed_events, event)

        if isinstance(question, Question) and question.can_answer is False:
            return None

        answer = await self.receive_data(can_skip=question.can_skip)

        # TODO: when the answer is a special token, should it then be added to
        # the interview history?

        return answer

    async def ask_probe(
        self, question: Question, probe: str, suggested_probe: str | None = None
    ) -> str:
        """Asks the user `probe` and returns the answer. `suggested_probe` is
        the suggestion it was asked from, under reword or strict, kept so it is
        not asked again. Only a question that takes answers is probed."""
        message = await self.preprocess_message(probe)
        timed_messages = await self.due_timed_messages()

        # Emitted together, as in `ask_question`.
        timed_events = self.timed_message_events(timed_messages)

        history_message = HistoryMessage(message=message)

        self.interview_history.add_probe(
            probe=Turn(question=history_message, suggested_probe=suggested_probe)
        )

        event = self.message_event(
            message,
            user_image=question.user_image,
            can_answer=question.can_answer,
            can_skip=question.can_skip,
            include_in_history=not question.exclude_from_history,
            question_id=question.id,
            suggested_probe=suggested_probe,
        )

        await self.emit_messages(*timed_events, event)

        answer = await self.receive_data(can_skip=question.can_skip)

        # TODO: when the answer is a special token, should it then be added to
        # the interview history?

        return answer

    async def due_timed_messages(self) -> list[tuple[TimedMessage, str]]:
        """Every timed message whose time has come and that has not been sent,
        earliest first, with the text to send for it.

        Timed from the start of the interview, not of this session: a resumed
        interview has `previous_time_spent` behind it already. One that fell
        due in an earlier session without being sent is due now.
        """
        if not self.interview_guide.timed_messages:
            return []

        elapsed = self.previous_time_spent + self.time_spent
        due = sorted(
            (
                tm
                for tm in self.interview_guide.timed_messages
                if elapsed > tm.time and tm.id not in self.sent_timed_messages
            ),
            key=lambda tm: tm.time,
        )

        return [
            (
                tm,
                await self.preprocess_message(
                    fill_variables_in_message(
                        text=tm.message, referable_values=self.referable_values
                    )
                ),
            )
            for tm in due
        ]

    def timed_message_events(
        self, timed_messages: list[tuple[TimedMessage, str]]
    ) -> list[MessageEmitted]:
        """The events for timed messages, to emit with the question or probe
        they precede (`emit_messages`).

        Built counts as sent: the host stores what it is sent, and a reconnect
        replays the stored history.
        """
        events = []

        for tm, text in timed_messages:
            self.interview_history.timed_messages.append(HistoryMessage(message=text))
            events.append(
                self.message_event(
                    text,
                    can_answer=False,
                    include_in_history=tm.include_in_history,
                    with_interview_structure=False,
                    timed_message_id=tm.id,
                    as_modal=tm.as_modal,
                )
            )
            self.sent_timed_messages.add(tm.id)

        return events

    @staticmethod
    def reads_own_answer(condition: Condition, carrier: QuestionIndex) -> bool:
        """Whether a condition reads the answer to the question it hangs off,
        `carrier` being that question's position in the guide. Such a one is
        checked once the question is answered: it reads that answer, and any
        earlier one it combines with is there by then."""
        return any(
            block.question_context.question_index == carrier
            for block in condition.blocks
        )

    def conditions_before(
        self, question: Question, carrier: QuestionIndex
    ) -> list[Condition]:
        """The question's conditions checked before it is asked."""
        return [
            condition
            for condition in question.conditions
            if not self.reads_own_answer(condition, carrier)
        ]

    def conditions_after(
        self, question: Question, carrier: QuestionIndex
    ) -> list[Condition]:
        """The question's conditions checked once its main answer is in."""
        return [
            condition
            for condition in question.conditions
            if self.reads_own_answer(condition, carrier)
        ]

    async def finish_question(
        self,
        question: Question,
        section_description: str,
        carrier: QuestionIndex,
        probe: bool = True,
    ) -> None:
        """Everything owed once the main answer is in: the question's rules on
        its own answer, then its probes. Shared by the live and the resumed
        path, so the two cannot drift apart.

        Starting the security check on the answer is left to the caller, which
        alone knows whether the answer just came in. Raises the condition
        exceptions; what they mean is the caller's to decide.
        """
        main_answer = self.interview_history.current_question.main_question.answer
        conditions_after = self.conditions_after(question, carrier)

        if (
            conditions_after
            # A resumed interview may have stopped after probing began, and
            # then the rules have been checked already.
            and self.interview_history.current_probe_index == 0
            and main_answer is not None
            and main_answer.message not in CustomToken
        ):
            # A security intervention takes precedence over the guide's
            # conditions.
            await self.resolve_security_check()
            await self.check_conditions(conditions_after, carrier=carrier)

        if probe and self.should_probe(question):
            await self.probe(question, section_description)

        await self.resolve_security_check()

    async def check_conditions(
        self, conditions: list[Condition], carrier: QuestionIndex
    ) -> None:
        """Evaluate every one of `conditions`, all due at the same moment, and
        take the strongest action among those that fire (`strongest_action`).

        All are evaluated, even once one has fired, so each evaluation is
        written down and the result does not depend on their order. They are
        evaluated at once: a classification condition is a model call, and
        those checked before a question keep the respondent waiting for it.
        """
        verdicts = await all_at_once(
            *(
                self.evaluate_condition(condition, carrier=carrier)
                for condition in conditions
            )
        )
        fired = [
            condition
            for condition, verdict in zip(conditions, verdicts, strict=True)
            if verdict
        ]

        action = strongest_action(condition.action for condition in fired)
        if action == ConditionAction.END_INTERVIEW:
            # Ended as the first of them to end it, in the question's order.
            raise next(c for c in fired if c.action == action).ended()
        if action is not None:
            raise_condition(action)

    async def evaluate_condition(
        self, condition: Condition, carrier: QuestionIndex
    ) -> bool:
        """Evaluate one condition and write the evaluation down. True only
        when it fires; an undecided one (None) does not."""
        contexts = [self.get_condition_context(block) for block in condition.blocks]

        condition_triggered = await self.condition_evaluator.evaluate_condition(
            contexts, condition
        )

        await self.host.emit(
            TaskRecorded(
                message_id=self.interview_history.current_message_id,
                task="evaluate_condition",
                content=condition.model_dump_json(),
                response=str(condition_triggered),
                # "<section>:<question>", both zero-based, matching the indices on a
                # message. A rule checked before its question is asked is written
                # against the *previous* question's last message.
                context=f"{carrier[0]}:{carrier[1]}",
            )
        )

        return condition_triggered is True

    def start_security_check(
        self, question: Question, section_description: str
    ) -> None:
        """Starts assessing the latest answer in the background, so that it runs
        alongside whatever is generated next.

        `resolve_security_check` must be awaited before the respondent is sent
        another message.
        """
        if self.security_agent is None:
            return

        assert self._security_check is None, "A security check is already pending"

        self._security_check = asyncio.create_task(
            self._assess_security(
                security_agent=self.security_agent,
                interview_framing=self.interview_guide.framing,
                section_description=section_description,
                question_description=question.description or "",
                # Read now, as the history moves on while the check runs.
                transcript=self.interview_history.get_transcript(
                    probing_context=ProbingContext.QUESTION
                ),
                message_id=self.interview_history.current_message_id,
            )
        )

    async def _assess_security(
        self,
        security_agent: SecurityAgent,
        interview_framing: str,
        section_description: str,
        question_description: str,
        transcript: str,
        message_id: int,
    ) -> TriggeredDecision | None:
        start_time = time.time()

        try:
            result = await security_agent.assess(
                interview_framing=interview_framing,
                section_description=section_description,
                question_description=question_description,
                transcript=transcript,
            )
        except ModelUnavailable:
            # Not a bad reply: the model is not there, and the probe generated
            # alongside would find the same. Raised, so the respondent hears
            # about it now rather than after that call has failed as well.
            raise
        except Exception as error:
            # The check runs on every answer; letting one bad reply end the
            # session would take the respondent's interview down with it and
            # protect nobody. The failure is logged and written down instead,
            # with no `reason`, so it reads as "nothing triggered" everywhere
            # a triggered decision is looked for.
            logger.exception("Security check failed in interview %s", self.interview_id)
            await self.host.emit(
                TaskRecorded(
                    message_id=message_id,
                    task="assess_security",
                    response=json.dumps({"error": f"{type(error).__name__}: {error}"}),
                    model=security_agent.model,
                    time_spend=int(time.time() - start_time),
                )
            )
            return None

        triggered = result.most_severe

        await self.host.emit(
            TaskRecorded(
                message_id=message_id,
                task="assess_security",
                reason=triggered.decision.name if triggered else None,
                response=result.assessment.model_dump_json(),
                model=security_agent.model,
                time_spend=int(time.time() - start_time),
            )
        )

        return triggered

    async def resolve_security_check(self) -> None:
        """Waits for the pending security check, if any, and acts on the
        decision it triggered."""
        if (security_check := self._security_check) is None:
            return

        self._security_check = None

        if (triggered := await security_check) is None:
            return

        decision = triggered.decision
        # Not run through `preprocess_message`, which may cut it at the first
        # question mark.
        message = decision.action_text.strip()

        self.interview_history.security_messages.append(HistoryMessage(message=message))

        # Shown in a modal rather than in the chat, so the chat itself is never
        # answered -- an override is answered in the modal.
        await self.send_data(
            message,
            can_answer=False,
            with_interview_structure=False,
            security_intervention=SecurityIntervention(
                action=decision.action,
                respondent_override=decision.respondent_override,
            ),
        )

        if (
            decision.respondent_override
            and await self.receive_security_override() == SecurityOverride.OVERRIDE
        ):
            return

        self.apply_security_action(decision.action)

    async def receive_security_override(self) -> SecurityOverride:
        """Waits for the respondent's answer to the intervention they were just
        shown."""
        message_id = self.interview_history.current_message_id + 1

        answer = await self.next_input(
            InputRequested(message_id=message_id, expects=InputKind.SECURITY_OVERRIDE),
            SecurityOverrideAnswer,
        )
        override = answer.answer

        await self.host.emit(
            UserMessageRecorded(
                message_id=message_id,
                content=override,
                message_type=MessageType.SECURITY_OVERRIDE,
                include_in_history=False,
            )
        )
        self.interview_history.security_messages.append(
            HistoryMessage(message=override)
        )

        return override

    def apply_security_action(self, action: SecurityAction) -> NoReturn:
        if action == ConditionAction.END_INTERVIEW:
            self.ended_by_security_check = True
            # The intervention the respondent was shown is the last word.
            raise EndInterviewCondition(ConditionEnding.NONE)

        raise_condition(action)

    def cancel_security_check(self) -> None:
        if (security_check := self._security_check) is not None:
            security_check.cancel()
            self._security_check = None

    def get_condition_context(self, block: ConditionBlock) -> Answer | None:
        """The answer a condition block reads, or None when there is none: the
        question was skipped by a condition, skipped by the respondent, never
        reached (a skipped section), or took no answer. The evaluator treats
        None as unknown rather than as a mismatch, so a rule reading a branch
        the respondent did not take neither crashes nor fires on it.

        A checkbox answer matched against options is read as the values
        ticked, split with the options of the item as it was shown -- in the
        respondent's language, which the condition's options are rendered
        in too."""
        section, question = block.question_context.question_index

        try:
            question_context = self.interview_history[section][question]
        except IndexError:
            return None

        main_answer = question_context.main_question.answer
        if main_answer is None or main_answer.message in CustomToken:
            return None

        probe_answers = [
            probe.answer.message
            for probe in question_context.probes
            if probe.answer and probe.answer.message not in CustomToken
        ]

        # A structured answer (a list, a ranking) is read as its description:
        # what a classifier can make sense of.
        main_text = question_context.main_question.answer_text or main_answer.message

        survey_item = question_context.main_question.survey_item
        match block.question_context.part:
            case "main" if (
                isinstance(survey_item, CheckboxItem)
                and block.trigger_type == ConditionTrigger.MATCH
            ):
                return split_checkbox_answer(main_answer.message, survey_item.options)
            case "main":
                return main_text
            case "probes":
                return "\n".join(probe_answers)
            case "both":
                return "\n".join([main_text, *probe_answers])
            case _:
                raise ValueError("Invalid part")

    async def probe(self, question: Question, section_description: str):
        # TODO:
        # - Should we also check if probes have been answered?

        self.probing_time = time.time()

        while self.within_probe_limits(question):
            transcript = self.interview_history.get_transcript(
                probing_context=question.probing_context
            )

            # Whether to go on and which suggestions are still open need
            # nothing from each other, and the probe needs both: judged side
            # by side, they cost one round trip before it instead of up to
            # three. Should probing stop, the suggestions were judged (and
            # logged) for nothing.
            go_on, open_probes = await all_at_once(
                self.can_probe(question, section_description),
                self.unanswered_suggestions(question, transcript),
            )
            if not go_on:
                break

            probe = await self.generate_probe(
                section_description=section_description,
                question=question,
                transcript=transcript,
                open_probes=open_probes,
            )

            # None: no suggestion is left to ask under reword or strict, or
            # the model wrote no probe. A plain break, not a condition, so the
            # security check on the last answer is still resolved by the caller.
            if probe is None:
                break

            if isinstance(probe, SuggestedProbe):
                text, suggested_probe = probe.question, probe.suggestion
            elif probe.lower().startswith(CustomToken.end_of_probe):
                break
            else:
                text, suggested_probe = probe, None

            # The last answer has to be acted on before the next probe is asked.
            await self.resolve_security_check()

            answer = await self.ask_probe(question, text, suggested_probe)

            if answer == CustomToken.skip_question:
                # NOTE: skipping a probe moves the interview to the next main
                # question
                raise SkipQuestionException

            self.start_security_check(question, section_description)

    async def generate_probe(
        self,
        section_description: str,
        question: Question,
        transcript: str,
        open_probes: list[str] | None = None,
    ) -> str | SuggestedProbe | None:
        """The next probe: picked from the open suggestions under reword or
        strict, None there once none is left to ask -- and None whenever the
        model wrote no probe, which ends the probing of this question.

        `open_probes` are the suggestions `unanswered_suggestions` left open,
        worked out here when not given."""
        if open_probes is None:
            open_probes = await self.unanswered_suggestions(question, transcript)
        previous_probes = [
            probe.question.message
            for probe in self.interview_history.current_question.probes
        ]

        # Without suggestions in the guide, reword and strict probe as loose.
        if question.probe_steering.must_use_suggestion and question.probes:
            if not open_probes:
                return None

            return await self.generate_suggested_probe(
                section_description=section_description,
                question=question,
                transcript=transcript,
                suggestions=open_probes,
                previous_probes=previous_probes,
            )

        suggested_probes = None
        if open_probes:
            suggested_probes = "\n".join("- " + probe for probe in open_probes)

        # The DICE strategies' probes are never asked: each is stored as a
        # `dice_probe` task under the message id of the probe that is, so the
        # two can be evaluated side by side later. One that came back empty is
        # stored with its error, and no reason to stop probing.
        for strategy, generate in (
            (
                ProbingStrategy.DICE_MASTER_TO_ONE_PROBE,
                self.probing_agent.generate_master_to_one_probe,
            ),
            (
                ProbingStrategy.DICE_ENSEMBLE_TO_MASTER_PROBE,
                self.probing_agent.generate_ensemble_to_master_probe,
            ),
            (
                ProbingStrategy.DICE_MASTER_TO_ENSEMBLE_TO_ONE_PROBE,
                self.probing_agent.generate_master_to_ensemble_to_one_probe,
            ),
        ):
            if strategy not in self.probing_strategies:
                continue
            start_time = time.time()
            try:
                response = await generate(
                    section_description=section_description,
                    question_description=question.description,  # ty:ignore[invalid-argument-type]
                    main_question=question.main_question,
                    transcript=transcript,
                    suggested_probes=suggested_probes,
                )
            except EmptyReplyError as error:
                logger.warning(
                    "The %s probe came back empty in interview %s",
                    strategy,
                    self.interview_id,
                    exc_info=True,
                )
                response = json.dumps({"error": f"{type(error).__name__}: {error}"})
            await self.host.emit(
                TaskRecorded(
                    message_id=self.interview_history.current_message_id + 1,
                    task="dice_probe",
                    reason=strategy,
                    response=response,
                    time_spend=int(time.time() - start_time),
                    model=self.probing_agent.model,
                )
            )

        start_time = time.time()
        try:
            return await self.probing_agent.generate_probe(
                section_description=section_description,
                question_description=question.description,  # ty:ignore[invalid-argument-type]
                main_question=question.main_question,
                transcript=transcript,
                suggested_probes=suggested_probes,
                probe_number=self.interview_history.current_probe_index + 1,
                max_probes=question.max_probes_n,
                previous_probes=previous_probes,
            )
        except EmptyReplyError as error:
            # Asked, an empty probe leaves the respondent to answer nothing.
            # The question has had the probes it is going to get.
            logger.exception("No probe was written in interview %s", self.interview_id)
            await self.host.emit(
                TaskRecorded(
                    message_id=self.interview_history.current_message_id + 1,
                    task="generate_probe",
                    response=json.dumps({"error": f"{type(error).__name__}: {error}"}),
                    time_spend=int(time.time() - start_time),
                    model=self.probing_agent.model,
                )
            )
            return None

    async def generate_suggested_probe(
        self,
        section_description: str,
        question: Question,
        transcript: str,
        suggestions: list[str],
        previous_probes: list[str],
    ) -> SuggestedProbe:
        """A probe picked from `suggestions` under reword or strict, written
        down with the suggestion it came from.

        Should the agent fail to pick one, the first suggestion is asked as
        written: still one of them, as the steering promises.
        """
        start_time = time.time()
        steering = question.probe_steering

        try:
            picked = await self.probing_agent.generate_suggested_probe(
                steering=steering,
                section_description=section_description,
                question_description=question.description or "",
                main_question=question.main_question,
                transcript=transcript,
                suggestions=suggestions,
                previous_probes=previous_probes,
            )
            response = {"suggestion": picked.suggestion, "question": picked.question}
        except ModelUnavailable:
            # The fallback is for a pick that went wrong. With no model, it
            # would ask a suggestion word for word and carry on as if nothing
            # were the matter.
            raise
        except Exception as error:
            logger.exception(
                "Picking a suggested probe failed in interview %s", self.interview_id
            )
            picked = SuggestedProbe(suggestion=suggestions[0], question=suggestions[0])
            response = {
                "suggestion": picked.suggestion,
                "question": picked.question,
                "error": f"{type(error).__name__}: {error}",
            }

        await self.host.emit(
            TaskRecorded(
                message_id=self.interview_history.current_message_id + 1,
                task="suggested_probe",
                reason=steering,
                content=json.dumps(suggestions),
                response=json.dumps(response),
                time_spend=int(time.time() - start_time),
                model=self.probing_agent.model,
            )
        )

        return picked

    def within_probe_limits(self, question: Question) -> bool:
        """Whether the question's limits, on the number of probes and on the
        time spent probing, leave room for another. Costs no model call, so
        it is checked before anything that does."""
        if (
            question.max_probes_n is not None
            and self.interview_history.current_probe_index >= question.max_probes_n
        ):
            return False

        return not (
            question.max_probes_time is not None
            and question.max_probes_time <= time.time() - self.probing_time
        )

    async def can_probe(self, question: Question, section_description: str) -> bool:
        """Whether to ask another probe: the limits leave room for one, and
        the latest answer neither refuses nor, if the guide asks for the
        check, leaves the question exhausted. The two run side by side."""
        if not self.within_probe_limits(question):
            return False

        if self.interview_history.current_probe_index == 0:
            return True

        if not question.check_if_exhausted:
            return not await self.contains_refusal()

        refused, exhausted = await all_at_once(
            self.contains_refusal(),
            self.has_main_question_been_exhausted(question, section_description),
        )
        return not (refused or exhausted)

    async def has_question_been_answered(self, question: str) -> bool:
        start_time = time.time()
        transcript = self.interview_history.get_transcript(with_excludes=True)
        response = await self.classification_agent.is_question_answered(
            question=question, transcript=transcript
        )

        time_spend = time.time() - start_time

        await self.host.emit(
            TaskRecorded(
                message_id=self.interview_history.current_message_id + 1,
                task="has_question_been_answered",
                content=question,
                response=str(response),
                time_spend=int(time_spend),
            )
        )

        return response

    async def unanswered_suggestions(
        self, question: Question, transcript: str
    ) -> list[str]:
        """The question's suggested probes, with their variables filled in,
        minus those already asked (as a probe's `suggested_probe`, or word
        for word) and those the respondent has already answered: shown to the
        probing agent, a suggestion that was answered, asked or not, tends to
        come back as a reworded repeat.

        Falls back to those not yet asked if the classification fails, so it
        can never stop the interview from probing -- unless the model is not
        there at all (`ModelUnavailable`), which the probe would hit next.
        """
        # Filled before pruning: an asked probe is compared as it was sent.
        suggestions = [
            fill_variables_in_message(
                text=suggestion, referable_values=self.referable_values
            )
            for suggestion in question.probes or []
        ]

        # Asked already, from its mark or word for word: certain without
        # asking the classifier, and still left out when it fails. The mark
        # is what catches a reworded one, whatever the respondent answered.
        asked = {
            _normalized(text)
            for probe in self.interview_history.current_question.probes
            for text in (probe.question.message, probe.suggested_probe)
            if text
        }
        suggestions = [s for s in suggestions if _normalized(s) not in asked]

        if not suggestions:
            return []

        start_time = time.time()
        try:
            answered = await self.classification_agent.answered_suggestions(
                transcript=transcript,
                main_question=question.main_question,
                suggestions=suggestions,
            )
        except ModelUnavailable:
            # The probe this feeds needs the same model: falling back would
            # only spend that call finding out.
            raise
        except Exception:
            logger.exception("Classifying answered suggestions failed")
            return suggestions

        await self.host.emit(
            TaskRecorded(
                message_id=self.interview_history.current_message_id + 1,
                task="answered_suggestions",
                content=json.dumps(suggestions),
                response=json.dumps(answered),
                time_spend=int(time.time() - start_time),
            )
        )

        return [suggestion for suggestion in suggestions if suggestion not in answered]

    async def has_main_question_been_exhausted(
        self, question: Question, section_description: str
    ) -> bool:
        start_time = time.time()
        # The description is given to the agent on its own, so it is left out
        # of the transcript.
        transcript = self.interview_history.current_question.transcribe()

        context = json.dumps(
            {
                "section_description": section_description,
                "question_description": question.description,
                "main_question": question.main_question,
            }
        )

        response = await self.classification_agent.is_question_exhausted(
            section_description=section_description,
            question_description=question.description or "",
            main_question=question.main_question,
            transcript=transcript,
        )

        time_spend = time.time() - start_time

        await self.host.emit(
            TaskRecorded(
                message_id=self.interview_history.current_message_id,
                task="has_question_been_exhausted",
                content=context,
                response=str(response),
                time_spend=int(time_spend),
            )
        )

        return response

    async def contains_refusal(self) -> bool:
        """Whether the latest answer refuses the question it answers.

        Only the latest turn is judged: a respondent who refused the main
        question may still answer a probe, and an earlier refusal must not
        stop the probing that follows it. The main question is given as
        context, without its answer, so a short reply to a probe can be read.
        """
        now = time.time()
        question = self.interview_history.current_question
        turn = self.interview_history.current_turn
        assert turn is not None, "No turn to check for a refusal"

        current_turn_transcript = turn.transcribe()
        contains_refusal = await self.classification_agent.contains_refusal(
            main_question=question.main_question.question.message,
            turn=current_turn_transcript,
        )
        time_spend = time.time() - now

        await self.host.emit(
            TaskRecorded(
                message_id=self.interview_history.current_message_id + 1,
                task="contains_refusal",
                content=current_turn_transcript,
                response=str(contains_refusal),
                time_spend=int(time_spend),
            )
        )

        return contains_refusal

    async def reformulate_question(
        self,
        question: Question,
        section_description: str,
        reason: ReformulationReason,
    ) -> str:
        start_time = time.time()

        transcript = self.interview_history.get_transcript(with_excludes=True)
        # Asked before the question joins the history, so its section has
        # shown nothing yet when this is the first question there.
        new_section = all(
            asked.main_question.question.skipped_by_condition
            for asked in self.interview_history.current_section.questions
        )

        try:
            # The question's suggested probes are left out: shown them, the
            # agent tends to fold one into the question as a second part.
            message = await self.reformulation_agent.reformulate_question(
                transcript=transcript,
                section_description=section_description,
                question_description=question.description or "",
                question=question.main_question,
                reason=reason,
                new_section=new_section,
            )
            response = message
        except EmptyReplyError as error:
            # The reformulation replaces the question; an empty one would
            # leave the respondent nothing to answer. Asked as written instead.
            logger.exception(
                "No reformulation was written in interview %s", self.interview_id
            )
            message = question.main_question
            response = json.dumps({"error": f"{type(error).__name__}: {error}"})

        time_spend = time.time() - start_time

        await self.host.emit(
            TaskRecorded(
                message_id=self.interview_history.current_message_id,
                task="reformulate_question",
                reason=reason,
                content=question.main_question,
                response=response,
                time_spend=int(time_spend),
                model=self.reformulation_agent.model,
            )
        )

        return message
