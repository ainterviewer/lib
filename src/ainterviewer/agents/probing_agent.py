import asyncio
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, create_model

from ainterviewer.agents.base import BaseAgent
from ainterviewer.agents.config import ProbingPromptSlots
from ainterviewer.agents.prompts.agent_prompts import ProbingAgentPrompts
from ainterviewer.agents.types import DiceStrategy
from ainterviewer.exceptions import StructuredOutputError
from ainterviewer.interview_guides.types import ProbeSteering
from ainterviewer.lpm.types import Message
from ainterviewer.types import LanguageCode, MessageRole
from ainterviewer.utils import strip_leading_filler


class SpecializedProbeType(BaseModel):
    event: bool = Field()
    emotion: bool = Field()


class DiceProbes(BaseModel):
    """DICE probing strategies to use in qualitative research interview.

    The DICE framework (Robinson, 2023) identifies four theoretically grounded
    probe types for eliciting rich, deep data in semi-structured interviews:

    - **descriptive**: Draws out an in-depth account of a specific episode across
      both its *outer landscape* (who was present, where, when, what happened,
      surrounding context) and *inner landscape* (recalled feelings, thoughts,
      and motivations). Best used early in an interview while rapport is being
      established.

    - **idiographic**: Moves the interviewee from *generic* memories (averaged,
      habitual, lacking temporal detail) into *specific* time-framed memories of
      a single instance. Two sub-types: an *example probe* ("Can you walk me
      through a specific time when that happened?") and a *time-specific probe*
      that anchors the interviewee to a particular moment or period.

    - **clarifying**: Unpacks the implicit meaning behind a word, phrase, or
      statement the interviewee has already used, facilitating deeper
      self-disclosure by making the unstated explicit. Typically laddered
      sequentially to progressively surface concealed layers of meaning.
      Better suited to the middle or later stages of an interview.

    - **explanatory**: Elicits the interviewee's *personal* causal attributions —
      why they believe an event occurred, what they feel led to an outcome, or
      what caused a particular feeling. Questions must emphasise the subjective
      nature of the explanation (e.g. "Why do you personally think X happened?")
      rather than inviting objective analysis. Reserved for later in the
      interview when the interviewee is ready to make complex inferences.
    """


DICE_SHORT_DESCRIPTION = (
    "The DICE probe type that is most relevant. "
    "'descriptive' develops outer and inner landscape detail of a specific episode. "
    "'idiographic' shifts the interviewee from generic to specific autobiographical memories. "
    "'clarifying' unpacks implicit meaning in a word or phrase the interviewee has used. "
    "'explanatory' elicits personal causal attributions for an event, outcome, or feeling."
)


class DiceProbesSingle(DiceProbes):
    probing_type: DiceStrategy = Field(..., description=DICE_SHORT_DESCRIPTION)


class DiceProbesMultiple(DiceProbes):
    probing_types: set[DiceStrategy] = Field(..., description=DICE_SHORT_DESCRIPTION)


# A second try when the reply does not fit the schema, as in `SecurityAgent`.
SUGGESTED_PROBE_ATTEMPTS = 2


@dataclass(frozen=True)
class SuggestedProbe:
    """A probe asked from one of the question's suggested probes."""

    suggestion: str
    """The suggestion it was chosen from, as written in the guide."""
    question: str
    """What is asked: the suggestion reworded, or as written under strict."""


def suggested_probe_model(
    steering: ProbeSteering, suggestions: list[str]
) -> type[BaseModel]:
    """The reply schema for picking one of `suggestions`, built per call so
    the choice is constrained to them.

    Under strict the suggestion is chosen by its text, which is then asked as
    returned: constrained decoding keeps it to one of the literals, so no
    number has to be mapped back. Under reword it is chosen by its number,
    since its text is not what is asked.
    """
    match steering:
        case ProbeSteering.STRICT:
            return create_model(
                "StrictSuggestedProbe",
                suggestion=(
                    Literal[tuple(suggestions)],  # ty:ignore[invalid-type-form]
                    Field(
                        description="The suggested probe to ask, exactly as written."
                    ),
                ),
            )
        case ProbeSteering.REWORD:
            return create_model(
                "RewordedSuggestedProbe",
                suggestion=(
                    Literal[tuple(range(1, len(suggestions) + 1))],  # ty:ignore[invalid-type-form]
                    Field(description="The number of the suggested probe chosen."),
                ),
                question=(
                    str,
                    Field(description="The chosen suggestion, reworded to ask."),
                ),
            )
        case _:
            raise ValueError(f"No suggested probe is picked under {steering}")


class ProbingAgent(BaseAgent[ProbingAgentPrompts]):
    def __init__(
        self,
        language: LanguageCode,
        interview_framing: str,
        few_shot_examples: list[str] | None = None,
        prompt_slots: ProbingPromptSlots | None = None,
        *args,
        **kwargs,
    ):
        """An agent that probes an interviewee based on an interview an interview guide and the answers."""
        # prompt_slots is forwarded through BaseAgent to ProbingAgentPrompts, which
        # uses it to render the (customizable) system and instruction prompts.
        super().__init__(*args, language=language, prompt_slots=prompt_slots, **kwargs)  # ty:ignore[parameter-already-assigned]

        self.interview_framing = interview_framing
        self.few_shot_examples = few_shot_examples
        self.messages = [
            {"role": MessageRole.SYSTEM, "content": self.prompts.system_prompt},
        ]

    # ############### #
    # General Probing #
    # ############### #
    async def generate_probe(
        self,
        section_description: str,
        question_description: str,
        main_question: str,
        transcript: str,
        suggested_probes: str | None,
        probe_number: int | None = None,
        max_probes: int | None = None,
        previous_probes: list[str] | None = None,
    ) -> str:
        probing_prompt = self.prompts.generate_probing_prompt(
            interview_framing=self.interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=transcript,
            suggested_probes=suggested_probes,
            few_shot_examples=self.few_shot_examples,
            probe_number=probe_number,
            max_probes=max_probes,
            previous_probes=previous_probes,
        )

        messages = self.messages + [
            Message(role=MessageRole.USER, content=probing_prompt)
        ]
        self.content_logger.debug("Generating probe: %s", messages)
        probe = strip_leading_filler(await self.chat_api(messages), self._language)
        self.content_logger.debug("Probe generated: %s", probe)
        return probe

    async def generate_suggested_probe(
        self,
        steering: ProbeSteering,
        section_description: str,
        question_description: str,
        main_question: str,
        transcript: str,
        suggestions: list[str],
        previous_probes: list[str],
    ) -> SuggestedProbe:
        """Ask one of `suggestions`: reworded under reword, as written under
        strict. Raises once the attempts run out, the last failure with it."""
        # Duplicates would collapse into one literal; dropping them keeps the
        # numbering under reword in step with the list shown.
        suggestions = list(dict.fromkeys(suggestions))
        response_model = suggested_probe_model(steering, suggestions)

        prompt = self.prompts.generate_suggested_probe_prompt(
            steering=steering,
            interview_framing=self.interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=transcript,
            suggestions=suggestions,
            previous_probes=previous_probes,
            response_schema=response_model.model_json_schema(),
        )
        messages = self.messages + [Message(role=MessageRole.USER, content=prompt)]

        self.content_logger.debug(
            "Generating %s suggested probe: %s", steering, messages
        )

        error: Exception | None = None
        for _ in range(SUGGESTED_PROBE_ATTEMPTS):
            try:
                reply = await self.chat_api(messages, response_format=response_model)
            except (ValidationError, StructuredOutputError) as exception:
                error = exception
                continue

            # Built at runtime, so its fields are read from the dump.
            choice = reply.model_dump()
            if steering == ProbeSteering.STRICT:
                probe = SuggestedProbe(
                    suggestion=choice["suggestion"], question=choice["suggestion"]
                )
            else:
                probe = SuggestedProbe(
                    suggestion=suggestions[choice["suggestion"] - 1],
                    question=strip_leading_filler(choice["question"], self._language),
                )

            self.content_logger.debug("Suggested probe generated: %s", probe)
            return probe

        assert error is not None
        raise error

    # ################### #
    # Specialized Probing #
    # ################### #

    async def _generate_specialized_probe(
        self,
        strategy_name: DiceStrategy,
        section_description: str,
        question_description: str,
        main_question: str,
        transcript: str,
        suggested_probes: str | None,
    ) -> dict[str, str]:
        """Generate a probe using a specific specialized probing strategy.

        Returns a dict with 'strategy' and 'question' keys.
        """
        probing_prompt = self.prompts.generate_specialized_probe_prompt(
            strategy_name=strategy_name,
            interview_framing=self.interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=transcript,
            suggested_probes=suggested_probes,
            few_shot_examples=self.few_shot_examples,
        )

        messages = self.messages + [
            Message(role=MessageRole.USER, content=probing_prompt)
        ]
        self.logger.debug("Generating specialized probe (%s)", strategy_name)
        question = strip_leading_filler(await self.chat_api(messages), self._language)
        self.content_logger.debug("Specialized probe (%s): %s", strategy_name, question)
        return {"strategy": strategy_name, "question": question}

    async def generate_master_to_one_probe(
        self,
        section_description: str,
        question_description: str,
        main_question: str,
        transcript: str,
        suggested_probes: str | None,
    ) -> str:
        """Master selects the single best strategy, then that strategy generates the probe.

        Steps:
            1. Master picks one strategy via structured output (DiceProbesSingle).
            2. The selected specialized agent generates the probe.
        """
        # Step 1: Master selects the best strategy
        probing_prompt = self.prompts.generate_master_to_one_prompt(
            interview_framing=self.interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=transcript,
            suggested_probes=suggested_probes,
            response_schema=DiceProbesSingle.model_json_schema(),
        )

        messages = self.messages + [
            Message(role=MessageRole.USER, content=probing_prompt)
        ]
        self.logger.debug("Master selecting probe strategy")
        selection = await self.chat_api(messages, response_format=DiceProbesSingle)
        self.logger.debug("Master selected strategy: %s", selection.probing_type)

        # Step 2: Selected specialized agent generates the probe
        result = await self._generate_specialized_probe(
            strategy_name=selection.probing_type,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            transcript=transcript,
            suggested_probes=suggested_probes,
        )
        return result["question"]

    async def generate_ensemble_to_master_probe(
        self,
        section_description: str,
        question_description: str,
        main_question: str,
        transcript: str,
        suggested_probes: str | None,
        strategy_names: set[DiceStrategy] | None = None,
    ) -> str:
        """All specialized agents generate probes concurrently, master picks the best.

        Steps:
            1. All specialized agents generate candidate probes in parallel.
            2. Master selects the best candidate.
        """
        # Step 1: All specialized agents generate probes concurrently
        if strategy_names is None:
            strategy_names = set(DiceStrategy)

        self.logger.debug(
            "Ensemble generating probes for strategies: %s", strategy_names
        )
        candidate_probes = await asyncio.gather(
            *(
                self._generate_specialized_probe(
                    strategy_name=strategy,
                    section_description=section_description,
                    question_description=question_description,
                    main_question=main_question,
                    transcript=transcript,
                    suggested_probes=suggested_probes,
                )
                for strategy in strategy_names
            )
        )

        # Step 2: Master selects the best candidate
        master_prompt = self.prompts.generate_ensemble_to_master_prompt(
            interview_framing=self.interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=transcript,
            suggested_probes=suggested_probes,
            candidate_probes=list(candidate_probes),
            few_shot_examples=self.few_shot_examples,
        )

        messages = self.messages + [
            Message(role=MessageRole.USER, content=master_prompt)
        ]

        self.logger.debug(
            "Master selecting best from %d candidates", len(candidate_probes)
        )

        probe = strip_leading_filler(await self.chat_api(messages), self._language)

        self.content_logger.debug("Master selected probe: %s", probe)

        return probe

    async def generate_master_to_ensemble_to_one_probe(
        self,
        section_description: str,
        question_description: str,
        main_question: str,
        transcript: str,
        suggested_probes: str | None,
    ) -> str:
        """Master selects relevant strategies, those generate probes concurrently, master picks the best.

        Steps:
            1. Master selects a subset of strategies via structured output (DiceProbesMultiple).
            2. Selected specialized agents generate candidate probes in parallel.
            3. Master selects the best candidate.
        """
        # Step 1: Master selects relevant strategies
        selection_prompt = self.prompts.generate_master_to_ensemble_prompt(
            interview_framing=self.interview_framing,
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            interview_transcript=transcript,
            suggested_probes=suggested_probes,
            response_schema=DiceProbesMultiple.model_json_schema(),
        )

        messages = self.messages + [
            Message(role=MessageRole.USER, content=selection_prompt)
        ]
        self.logger.debug("Master selecting ensemble strategies")
        selection = await self.chat_api(messages, response_format=DiceProbesMultiple)
        selected_strategies = selection.probing_types
        self.logger.debug("Master selected strategies: %s", selected_strategies)

        # Steps 2 & 3: Delegate to ensemble_to_master with the selected subset
        return await self.generate_ensemble_to_master_probe(
            section_description=section_description,
            question_description=question_description,
            main_question=main_question,
            transcript=transcript,
            suggested_probes=suggested_probes,
            strategy_names=selected_strategies,
        )
