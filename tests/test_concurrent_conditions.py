"""Classification conditions are model calls, so they are made at once: the
evaluations of a block, the blocks of a condition, and the conditions due at
the same moment. A model that is not there still comes out as
`ModelUnavailable`, unwrapped, with the calls still running cancelled.

The classifier here answers only once every call it expects is in flight, so
calls made one after another time out instead of passing.
"""

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from ainterviewer.agents.config import AgentConfigs
from ainterviewer.config import InterviewConfig
from ainterviewer.exceptions import ModelUnavailable, UnavailableReason
from ainterviewer.interfaces import OutgoingMessage
from ainterviewer.interview import AInterviewer
from ainterviewer.interview_guides import InterviewGuide
from ainterviewer.interview_guides.conditions import (
    Condition,
    ConditionBlock,
    ConditionEvaluation,
    ConditionEvaluator,
    QuestionContext,
)
from ainterviewer.interview_guides.types import ConditionAction, ConditionTrigger
from ainterviewer.types import MessageType

UNAVAILABLE = ModelUnavailable("test", UnavailableReason.BUSY, retry_after=5)

# Taken before `no_sleep` replaces `asyncio.sleep` for the interview.
_yield = asyncio.sleep


async def _let_cancellations_land() -> None:
    """A cancelled task wakes on a later turn of the loop than the error
    that cancelled it reaches the test."""
    for _ in range(3):
        await _yield(0)


class GatedClassifier:
    """Answers each instruction from `answers` once `expected` calls have
    started. An instruction mapped to an exception raises it; one missing from
    `answers` never answers, and is recorded if it is cancelled."""

    def __init__(self, expected: int, answers: dict[str, bool | Exception]):
        self.expected = expected
        self.answers = answers
        self.started: list[str] = []
        self.cancelled: list[str] = []
        self._all_in = asyncio.Event()

    async def classify(
        self, text: str, next_question_instruction: str, *args, **kwargs
    ) -> bool:
        instruction = next_question_instruction
        self.started.append(instruction)
        if len(self.started) == self.expected:
            self._all_in.set()
        await asyncio.wait_for(self._all_in.wait(), timeout=1)

        if instruction not in self.answers:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.append(instruction)
                raise

        answer = self.answers[instruction]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _classification_block(*instructions: str, combine_next=None) -> ConditionBlock:
    evaluations = [
        ConditionEvaluation(trigger_value=instruction, combine_next="AND")
        for instruction in instructions
    ]
    evaluations[-1].combine_next = None
    return ConditionBlock(
        question_context=QuestionContext(
            question_index=(0, 0), question_id=uuid.uuid4(), part="main"
        ),
        evaluation=evaluations,
        trigger_type=ConditionTrigger.CLASSIFICATION,
        combine_next=combine_next,
    )


# ── The evaluator ───────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_evaluations_of_a_block_run_at_once():
    classifier = GatedClassifier(2, {"employed": True, "married": True})
    block = _classification_block("employed", "married")

    assert await ConditionEvaluator(classifier).evaluate_block("text", block) is True


@pytest.mark.anyio
async def test_blocks_of_a_condition_run_at_once():
    classifier = GatedClassifier(2, {"employed": False, "student": True})
    condition = Condition(
        action=ConditionAction.SKIP_QUESTION,
        blocks=[
            _classification_block("employed", combine_next="OR"),
            _classification_block("student"),
        ],
    )

    result = await ConditionEvaluator(classifier).evaluate_condition(
        ["text", "text"], condition
    )

    assert result is True


@pytest.mark.anyio
async def test_blocks_are_combined_in_order():
    # (True OR False) AND False is False; True OR (False AND False) is True.
    classifier = GatedClassifier(3, {"a": True, "b": False, "c": False})
    condition = Condition(
        action=ConditionAction.SKIP_QUESTION,
        blocks=[
            _classification_block("a", combine_next="OR"),
            _classification_block("b", combine_next="AND"),
            _classification_block("c"),
        ],
    )

    result = await ConditionEvaluator(classifier).evaluate_condition(
        ["text"] * 3, condition
    )

    assert result is False


@pytest.mark.anyio
async def test_a_malformed_condition_costs_no_call():
    classifier = AsyncMock()
    condition = Condition(
        action=ConditionAction.SKIP_QUESTION,
        blocks=[_classification_block("a"), _classification_block("b")],
    )

    with pytest.raises(ValueError, match="combine_next"):
        await ConditionEvaluator(classifier).evaluate_condition(
            ["text", "text"], condition
        )

    classifier.classify.assert_not_called()


@pytest.mark.anyio
async def test_an_unavailable_model_cancels_the_other_blocks():
    classifier = GatedClassifier(2, {"employed": UNAVAILABLE})
    condition = Condition(
        action=ConditionAction.SKIP_QUESTION,
        blocks=[
            _classification_block("employed", combine_next="OR"),
            _classification_block("student"),
        ],
    )

    with pytest.raises(ModelUnavailable):
        await ConditionEvaluator(classifier).evaluate_condition(
            ["text", "text"], condition
        )
    await _let_cancellations_land()

    assert classifier.cancelled == ["student"]


# ── The interview loop ──────────────────────────────────────────────────────

Q1, Q2 = uuid.uuid4(), uuid.uuid4()


def _rule(action: str, instruction: str) -> dict:
    return {
        "action": action,
        "blocks": [
            {
                "question_context": {"question_id": Q1, "question_index": (0, 0)},
                "evaluation": [{"trigger_value": instruction}],
                "trigger_type": "classification",
            }
        ],
    }


GUIDE = InterviewGuide.model_validate(
    {
        "framing": "Framing",
        "question_sections": [
            {
                "description": "Work",
                "questions": [
                    {
                        "id": Q1,
                        "main_question": "Where do you work?",
                        "max_probes_n": 0,
                    },
                    {
                        "id": Q2,
                        "main_question": "How long have you worked there?",
                        "max_probes_n": 0,
                        "conditions": [
                            _rule("skip_probes", "employed"),
                            _rule("skip_question", "student"),
                        ],
                    },
                ],
            }
        ],
    }
)


class Respondent:
    def __init__(self):
        self.asked: list[str] = []

    async def send_data(self, data) -> None:
        if isinstance(data, OutgoingMessage):
            self.asked.append(data.content)

    async def receive_message(self, message_id: int, message_type=None):
        return "I study at the university", message_type or MessageType.TEXT, None


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("ainterviewer.interview.asyncio.sleep", AsyncMock())


def _interviewer(classifier: GatedClassifier, respondent: Respondent, db: MagicMock):
    interviewer = AInterviewer(
        io=MagicMock(
            send_data=AsyncMock(side_effect=respondent.send_data),
            receive_message=AsyncMock(side_effect=respondent.receive_message),
        ),
        db=db,
        interview_guide=GUIDE.model_copy(deep=True),
        config=InterviewConfig.model_validate({}),
        agent_configs=AgentConfigs.model_validate({}),
        project_id=uuid.uuid4(),
        interview_id=uuid.uuid4(),
    )
    interviewer.condition_evaluator = ConditionEvaluator(classifier)
    return interviewer


@pytest.mark.anyio
async def test_conditions_due_together_run_at_once():
    classifier = GatedClassifier(2, {"employed": False, "student": True})
    respondent, db = Respondent(), MagicMock()

    await _interviewer(classifier, respondent, db).handle_sections()

    assert respondent.asked == ["Where do you work?"]
    evaluations = [
        call
        for call in db.insert_task.call_args_list
        if call.kwargs["task"] == "evaluate_condition"
    ]
    assert sorted(call.kwargs["response"] for call in evaluations) == [
        "False",
        "True",
    ]


@pytest.mark.anyio
async def test_an_unavailable_model_comes_out_unwrapped():
    classifier = GatedClassifier(2, {"employed": UNAVAILABLE})
    respondent, db = Respondent(), MagicMock()

    with pytest.raises(ModelUnavailable) as raised:
        await _interviewer(classifier, respondent, db).handle_sections()
    await _let_cancellations_land()

    assert raised.value is UNAVAILABLE
    assert classifier.cancelled == ["student"]
