from typing import Literal

from pydantic import BaseModel, create_model

from ainterviewer.agents.base import BaseAgent
from ainterviewer.agents.prompts.agent_prompts import ClassificationAgentPrompts
from ainterviewer.lpm.types import Message
from ainterviewer.types import MessageRole


class BinaryClassificationModel(BaseModel):
    classification: bool


class AnsweredSuggestionsModel(BaseModel):
    #: 1-based numbers of the suggestions the respondent has answered.
    answered: list[int]


class RefusalModel(BaseModel):
    refused: bool


class ExhaustedModel(BaseModel):
    exhausted: bool


class AnsweredQuestionModel(BaseModel):
    answered: bool


def generate_classification_model(
    name: str,
    options: list[str],
    multilable: bool = False,
) -> type[BaseModel]:
    """
    Usage:
        CarColor = generate_classification_model("CarColor", ["red", "blue", "green"])
        CarColor(response="red")
    """
    if multilable:
        response = list[Literal[*options]]  # ty: ignore[invalid-type-form]
    else:
        response = Literal[*options]  # ty: ignore[invalid-type-form]

    return create_model(name, response=response)


def generate_scoring_model(
    name: str,
    options: list[int],
):
    values = Literal[*options]  # ty: ignore[invalid-type-form]
    return create_model(name, value=values)


class ClassificationAgent(BaseAgent[ClassificationAgentPrompts]):
    """Judgements on the interview: whether the latest answer refuses its
    question, whether a question is exhausted or already answered, which
    suggested probes are answered. Each has its own prompt; `classify` is
    left for the criteria a guide's conditions are written in.

    TODO(#25): a judgement comes with no measure of how sure the model is of
    it. Not the log prob of its answer token: that follows the model's
    reasoning and comes out near-certain either way. See the issue for what
    was measured and the options.
    """

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.messages += [
            Message(role=MessageRole.SYSTEM, content=self.prompts.system_prompt)
        ]

    async def classify(
        self,
        text: str,
        next_question_instruction: str,
        interview_history: str | None = None,
        classification_examples=None,
    ) -> bool:
        message = self.prompts.generate_classification_prompt(
            text,
            next_question_instruction,
            interview_history,
            classification_examples,
        )

        self.content_logger.debug("classifying text: %s", message)

        messages: list[Message] = self.messages + [
            {"role": MessageRole.USER, "content": message}
        ]

        response = await self.chat_api(
            messages, response_format=BinaryClassificationModel
        )

        self.content_logger.debug("classification response: %s", response)

        return response.classification

    async def answered_suggestions(
        self,
        transcript: str,
        main_question: str,
        suggestions: list[str],
    ) -> list[str]:
        """The suggested probes the respondent has already answered somewhere
        in `transcript`, asked or not, in the order given."""
        message = self.prompts.generate_answered_suggestions_prompt(
            transcript, main_question, suggestions
        )

        self.content_logger.debug("classifying answered suggestions: %s", message)

        messages: list[Message] = self.messages + [
            {"role": MessageRole.USER, "content": message}
        ]

        response = await self.chat_api(
            messages, response_format=AnsweredSuggestionsModel
        )

        self.content_logger.debug("answered suggestions response: %s", response)

        numbers = set(response.answered)
        return [
            suggestion
            for number, suggestion in enumerate(suggestions, 1)
            if number in numbers
        ]

    async def contains_refusal(self, main_question: str, turn: str) -> bool:
        """Whether the answer in `turn`, a follow-up to `main_question`,
        declines it or asks to move on."""
        message = self.prompts.generate_refusal_prompt(main_question, turn)
        response = await self._judge("refusal", message, RefusalModel)
        return response.refused

    async def is_question_exhausted(
        self,
        section_description: str,
        question_description: str,
        main_question: str,
        transcript: str,
    ) -> bool:
        """Whether the answers in `transcript`, the question's own, already
        cover what the question sets out to learn."""
        message = self.prompts.generate_exhausted_prompt(
            section_description, question_description, main_question, transcript
        )
        response = await self._judge("exhaustion", message, ExhaustedModel)
        return response.exhausted

    async def is_question_answered(self, question: str, transcript: str) -> bool:
        """Whether the respondent has already answered `question`, a main
        question not yet asked, somewhere in `transcript`."""
        message = self.prompts.generate_answered_question_prompt(question, transcript)
        response = await self._judge(
            "answered question", message, AnsweredQuestionModel
        )
        return response.answered

    async def _judge[M: BaseModel](
        self, what: str, message: str, response_format: type[M]
    ) -> M:
        self.content_logger.debug("classifying %s: %s", what, message)

        messages: list[Message] = self.messages + [
            {"role": MessageRole.USER, "content": message}
        ]
        response = await self.chat_api(messages, response_format=response_format)

        self.content_logger.debug("%s response: %s", what, response)

        return response

    async def classify_multi(
        self,
        text: str,
        options: list[str],
        multilabel: bool = False,
    ) -> BaseModel:
        raise NotImplementedError

    async def score(
        self,
        text: str,
        options: list[int],
    ) -> BaseModel:
        raise NotImplementedError
