from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from ainterviewer.interview_guides import InterviewGuide
from ainterviewer.interview_guides.survey_items import SurveyItem
from ainterviewer.interview_guides.types import ProbingContext, SecurityIntervention
from ainterviewer.lpm.types import CustomToken
from ainterviewer.types import MessageRole, MessageType

type SectionsRange = int | slice | list[int] | None


class DictLikeModel:
    def get(self, key: str, default: Any = None) -> Any:
        """
        Implements dictionary-like .get() method for Pydantic models
        """
        return getattr(self, key, default)


class HistoryRecord(BaseModel):
    """One stored message, in the shape the engine reads it back.

    The host stores what the engine emits and hands it back as these to resume
    an interview or rebuild its chunks. It carries no guide data: the survey
    item and image a message was sent with are looked up by its coordinates in
    the interview's own guide, so the host never has to keep guide models in
    the engine's shape.
    """

    message_id: int
    role: MessageRole
    content: str
    message_type: MessageType = MessageType.TEXT
    # Zero-based, except `sub_question`: 0 is the main question and probes
    # count from 1. All None for messages outside the interview structure.
    section: int | None = None
    main_question: int | None = None
    sub_question: int | None = None
    is_introduction: bool = False
    outro: bool = False
    # Set on a timed message only: the guide's `TimedMessage.id`.
    timed_message_id: UUID | None = None
    skipped_by_condition: bool = False
    include_in_history: bool = True
    can_answer: bool = True
    security_intervention: SecurityIntervention | None = None
    # On a probe asked from one of the question's suggested probes: that
    # suggestion, with its variables filled in.
    suggested_probe: str | None = None


class HistoryMessage(BaseModel):
    message: str
    skipped_by_condition: bool = False


class Turn(BaseModel):
    question: HistoryMessage
    answer: HistoryMessage | None = None
    # The survey item presented with the question, when there was one. Carried
    # here so a turn can be told apart from a free-text one after the fact --
    # `HistoryMessage` holds only text, and a closed-ended answer ("Agree", "4")
    # is worth very little on its own to anything reading the history back.
    survey_item: SurveyItem | None = None
    # The suggested probe this turn was asked from, under reword or strict
    # steering, with its variables filled in. Under reword the question is
    # worded differently, so this is what tells the suggestion was asked.
    suggested_probe: str | None = None

    @property
    def is_free_text(self) -> bool:
        """True when this turn elicited free text from the respondent.

        A control token ("skip this question") is an instruction to the
        interview loop, not an answer, so it does not count.
        """
        if self.answer is None or self.survey_item is not None:
            return False
        return self.answer.message.strip() not in CustomToken

    @property
    def answer_text(self) -> str | None:
        """The answer as a reader should see it: an item that stores an
        encoding of its answer (a grid's JSON) describes it."""
        if self.answer is None:
            return None
        if self.survey_item is not None:
            return self.survey_item.describe_answer(self.answer.message)
        return self.answer.message

    def answer_label(self, with_survey_type: bool = False) -> str:
        if with_survey_type and self.survey_item is not None:
            return f"A ({self.survey_item.type})"
        return "A"

    def transcribe(self, with_survey_labels: bool = False) -> str:
        """Render this turn as ``Q: …`` and, once answered, ``A: …``."""
        transcript = "Q: " + self.question.message
        if (answer := self.answer_text) is not None:
            transcript += f"\n{self.answer_label(with_survey_labels)}: " + answer
        return transcript


class InterviewHistory(BaseModel):
    introduction: HistoryMessage | None = None
    sections: list[SectionHistory] = Field(default_factory=list)
    outro: HistoryMessage | None = None
    timed_messages: list[HistoryMessage] = Field(default_factory=list)
    # Security interventions and the respondent's answers to them. Kept out of
    # the transcript, but counted like every other message.
    security_messages: list[HistoryMessage] = Field(default_factory=list)
    is_finished: bool = False

    @property
    def current_section(self) -> SectionHistory:
        return self.sections[-1]

    @property
    def current_question(self) -> QuestionHistory:
        return self.current_section.questions[-1]

    @property
    def current_turn(self) -> Turn | None:
        """The turn the next answer belongs to, or None before the first question.

        The mirror of `add_answer`: probes are answered last-first, and a
        question with no probes is answered on its main turn. Anything that
        needs to know what kind of answer is coming -- a survey item was
        presented, or free text was invited -- reads it off the turn here
        rather than rediscovering it from the guide, which cannot tell a probe
        on a survey question apart from the survey question itself.
        """
        try:
            question = self.current_question
        except IndexError:
            return None

        return question.probes[-1] if question.probes else question.main_question

    @property
    def current_section_index(self) -> int:
        return max(len(self.sections) - 1, 0)

    @property
    def current_question_index(self) -> int | None:
        try:
            questions = self.current_section.questions
        except IndexError:
            return None
        return len(questions) - 1 if questions else None

    @property
    def current_probe_index(self) -> int:
        try:
            return max(len(self.current_question.probes), 0)
        except IndexError:
            return 0

    @property
    def n_questions(self) -> int:
        return sum([len(section.questions) for section in self.sections])

    @property
    def current_message_id(self) -> int:
        count = 0

        if self.introduction:
            count += 1

        count += len(self.timed_messages)
        count += len(self.security_messages)

        for section in self.sections:
            for question in section.questions:
                count += 1
                if question.main_question.answer:
                    count += 1

                for probe in question.probes:
                    count += 1
                    if probe.answer:
                        count += 1

        if self.outro:
            count += 1

        if self.is_finished:
            count += 1

        return count

    def __getitem__(self, key: int) -> SectionHistory:
        return self.sections[key]

    def add_section(self, section_description: str):
        section = SectionHistory(description=section_description)
        self.sections.append(section)

        return section

    def add_question(
        self,
        question_description: str | None,
        main_question: Turn,
        image: ImageHistory | None = None,
        exclude_from_history: bool = False,
    ):
        question = QuestionHistory(
            description=question_description,
            main_question=main_question,
            image=image,
            exclude_from_history=exclude_from_history,
        )
        self.current_section.questions.append(question)

        return question

    def add_probe(self, probe: Turn):
        self.current_question.probes.append(probe)

    def add_answer(self, answer: HistoryMessage):
        if self.current_question.probes:
            self.current_question.probes[-1].answer = answer
        else:
            self.current_question.main_question.answer = answer

    def get_transcript(
        self,
        section_range: SectionsRange = None,
        probing_context: ProbingContext | None = None,
        with_introduction: bool = True,
        with_descriptions: bool = False,
        with_images: bool = True,
        with_excludes: bool = False,
    ) -> str:
        sections = self._get_sections(section_range)

        transcript = ""

        if with_introduction and (introduction := self.introduction):
            transcript += "Q: " + introduction.message + "\n\n"

        if probing_context := probing_context:
            match probing_context:
                case ProbingContext.SECTION:
                    transcript += self.current_section.transcribe() + "\n"
                case ProbingContext.QUESTION:
                    transcript += self.current_question.transcribe() + "\n"

        else:
            for section in sections:
                transcript += (
                    section.transcribe(
                        with_descriptions=with_descriptions,
                        with_images=with_images,
                        with_excludes=with_excludes,
                    )
                    + "\n"
                )

        if self.outro:
            transcript += self.outro.message + "\n\n"

        return transcript.strip()

    def _get_sections(
        self, section_range: SectionsRange = None
    ) -> list[SectionHistory]:

        if section_range is None:
            sections = self.sections
        elif isinstance(section_range, int):
            sections = [self.sections[section_range]]
        elif isinstance(section_range, slice):
            sections = self.sections[section_range]
        elif isinstance(section_range, (list, tuple)):
            sections = [self.sections[i] for i in section_range]
        else:
            raise TypeError(f"Unsupported section_range type: {type(section_range)}")

        return sections

    def process_history(
        self, interview_history: list[HistoryRecord], interview_guide: InterviewGuide
    ):
        """Backfill messages to the history"""
        message = None

        for message in interview_history:
            history_message = HistoryMessage(
                message=message.content,
                skipped_by_condition=message.skipped_by_condition,
            )

            if (
                message.security_intervention is not None
                or message.message_type == MessageType.SECURITY_OVERRIDE
            ):
                self.security_messages.append(history_message)
                continue

            # TODO: Fix for surveys
            if message.role.value == "assistant":
                if message.is_introduction:
                    self.introduction = history_message
                elif message.outro:
                    self.outro = history_message
                elif message.timed_message_id is not None:
                    self.timed_messages.append(history_message)
                elif message.section is None or message.main_question is None:
                    # Sent outside the interview structure
                    # (`with_interview_structure=False`), so it belongs to no
                    # question group: the end-of-interview control token, and
                    # anything else without coordinates that is not the
                    # introduction, the outro, or a timed message. Indexing the
                    # sections with None raised a TypeError here, which made
                    # every *completed* interview impossible to reconstruct --
                    # invisible on the resume path, which never replays one.
                    continue
                else:
                    try:
                        section = self[message.section]
                    except IndexError:
                        section = self.add_section(
                            interview_guide.question_sections[
                                message.section
                            ].description
                        )

                    if message.sub_question == 0:
                        # A main question is sent with its guide question's
                        # survey item and image, so they are read from there.
                        guide_question = interview_guide.question_sections[
                            message.section
                        ].questions[message.main_question]
                        image = guide_question.image
                        section.add_question(
                            guide_question.description,
                            main_question=Turn(
                                question=history_message,
                                survey_item=guide_question.survey_item,
                            ),
                            exclude_from_history=not message.include_in_history,
                            image=ImageHistory(
                                primer=HistoryMessage(message=primer)
                                if (primer := image.primer)
                                else None,
                                description=HistoryMessage(message=image.description),
                            )
                            if image
                            else None,
                        )
                    else:
                        # Probes are never sent with a survey item.
                        question = section[message.main_question]
                        question.add_probe(
                            Turn(
                                question=history_message,
                                suggested_probe=message.suggested_probe,
                            )
                        )

            if message.role == "user":
                if message.sub_question is None or not self.sections:
                    continue
                if message.sub_question == 0:
                    self.current_question.main_question.answer = history_message
                else:
                    # sub questions in the database are 1 indexed,
                    # since sub question 0 is the main question
                    self.current_question.probes[
                        message.sub_question - 1
                    ].answer = history_message

        return message


class SectionHistory(BaseModel):
    description: str
    questions: list[QuestionHistory] = Field(default_factory=list)

    def __getitem__(self, key: int) -> QuestionHistory:
        return self.questions[key]

    def add_question(
        self,
        question_description: str | None,
        main_question: Turn,
        image: ImageHistory | None = None,
        exclude_from_history: bool = False,
    ):
        question = QuestionHistory(
            description=question_description,
            main_question=main_question,
            image=image,
            exclude_from_history=exclude_from_history,
        )
        self.questions.append(question)

        return question

    def transcribe(
        self,
        with_descriptions: bool = False,
        with_images: bool = True,
        with_excludes: bool = False,
        with_survey_labels: bool = False,
    ) -> str:
        """Render the section as a transcript of its question groups.

        `with_survey_labels` is passed straight through to each group -- see
        `QuestionHistory.transcribe`. Off by default so what the agents read is
        unchanged; the embedding path turns it on, because a section is where a
        closed answer and the open questions that follow it sit together, and a
        vector should not read a click as a sentence.
        """
        transcript = ""

        if with_descriptions:
            transcript += self.description + "\n\n"

        for i, question in enumerate(self.questions):
            # Exclude questions skipped by condition
            if question.main_question.question.skipped_by_condition:
                continue

            if (
                with_excludes
                # Always add the transcript of the last question:
                or i == len(self.questions) - 1
                or not question.exclude_from_history
            ):
                transcript += (
                    question.transcribe(
                        with_descriptions=with_descriptions,
                        with_image=with_images,
                        with_survey_labels=with_survey_labels,
                    )
                    + "\n"
                )

        return transcript.strip()


class QuestionHistory(BaseModel):
    description: str | None
    main_question: Turn
    probes: list[Turn] = Field(default_factory=list)
    image: ImageHistory | None = None
    exclude_from_history: bool = False

    @property
    def answers(self) -> list[HistoryMessage]:
        answers = [answer] if (answer := self.main_question.answer) else []
        answers.extend([answer for probe in self.probes if (answer := probe.answer)])
        return answers

    @property
    def questions(self) -> list[HistoryMessage]:
        questions = [self.main_question.question] + [
            question for probe in self.probes if (question := probe.question)
        ]
        return questions

    @property
    def turns(self) -> list[Turn]:
        return [self.main_question] + self.probes

    @property
    def has_free_text_answer(self) -> bool:
        """True when any turn in this question group carries a free-text answer.

        A group with none of them is pure survey scaffolding -- a closed item
        and its option value -- and embedding it produces near-duplicate
        vectors that crowd out real answers in nearest-neighbour results.
        """
        return any(turn.is_free_text for turn in self.turns)

    def __getitem__(self, key: int) -> Turn:
        return self.probes[key]

    def add_probe(self, probe: Turn):
        self.probes.append(probe)

    def transcribe(
        self,
        with_descriptions: bool = False,
        with_image: bool = True,
        with_survey_labels: bool = False,
    ) -> str:
        """Render this question group as a small Q/A transcript.

        `with_survey_labels` marks closed-ended answers with the survey item
        type that produced them (``A (likert): Agree``). It defaults off so the
        text handed to the agents is unchanged; the embedding path turns it on,
        where the distinction between a chosen option and a written answer is
        worth spending tokens on.
        """
        transcript = ""

        if with_descriptions and self.description:
            transcript += self.description + "\n\n"

        if with_image and self.image:
            if primer := self.image.primer:
                transcript += f"Q: {primer.message}\n"
            transcript += (
                "Q: An image has been shown to the user with the following description:\n"
                f"{self.image.description.message}\n"
            )

        # An answered main question runs straight into its first probe; every
        # other turn is followed by a blank line.
        transcript += self.main_question.transcribe(with_survey_labels) + "\n"
        if self.main_question.answer_text is None:
            transcript += "\n"

        for probe in self.probes:
            transcript += probe.transcribe(with_survey_labels) + "\n\n"

        return transcript.strip()


class ImageHistory(BaseModel):
    primer: HistoryMessage | None = None
    description: HistoryMessage
