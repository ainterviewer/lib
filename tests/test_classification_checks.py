"""The checks the interview asks the classification agent for -- a refusal,
an exhausted question, an already answered one -- each with its own prompt,
and the ones before a probe run side by side."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from ainterviewer.agents.classification_agent import (
    AnsweredQuestionModel,
    ClassificationAgent,
    ExhaustedModel,
    RefusalModel,
)
from ainterviewer.exceptions import ModelUnavailable, UnavailableReason
from ainterviewer.interview_guides.history import HistoryMessage, Turn
from tests.test_condition_branches import Respondent, _interviewer
from tests.test_interview_loop import _plain_guide

UNAVAILABLE = ModelUnavailable("test", UnavailableReason.STARTING, retry_after=60)


def _probed(**first):
    """An interviewer one probe into its first question."""
    guide = _plain_guide(**first)
    interviewer = _interviewer(guide, Respondent({}))
    history = interviewer.interview_history
    history.add_section("Section")
    history.add_question(
        question_description="",
        main_question=Turn(question=HistoryMessage(message="First?")),
    )
    history.add_answer(HistoryMessage(message="Yes"))
    history.add_probe(probe=Turn(question=HistoryMessage(message="Why?")))
    history.add_answer(HistoryMessage(message="Rather not say"))
    return interviewer, guide.question_sections[0].questions[0]


# ── What each check reads ───────────────────────────────────────────────────


@pytest.mark.anyio
async def test_a_refusal_is_judged_on_the_latest_turn_under_its_main_question():
    interviewer, _ = _probed()
    judge = interviewer.classification_agent.contains_refusal = AsyncMock(
        return_value=True
    )

    assert await interviewer.contains_refusal() is True
    assert judge.call_args.kwargs == {
        "main_question": "First?",
        "turn": "Q: Why?\nA: Rather not say",
    }


@pytest.mark.anyio
async def test_an_answered_question_is_judged_on_the_interview_so_far():
    interviewer, _ = _probed()
    judge = interviewer.classification_agent.is_question_answered = AsyncMock(
        return_value=False
    )

    assert await interviewer.has_question_been_answered("Second?") is False
    kwargs = judge.call_args.kwargs
    assert kwargs["question"] == "Second?"
    assert "A: Rather not say" in kwargs["transcript"]


@pytest.mark.parametrize(
    ("method", "kwargs", "reply", "expected", "in_prompt"),
    [
        (
            "contains_refusal",
            {"main_question": "First?", "turn": "Q: Why?\nA: Pass"},
            RefusalModel(refused=True),
            True,
            [
                "<main_question>\nFirst?\n</main_question>",
                "<exchange>\nQ: Why?\nA: Pass\n</exchange>",
                '{"refused": true or false}',
            ],
        ),
        (
            "is_question_exhausted",
            {
                "section_description": "About work",
                "question_description": "Stop once the reason is clear.",
                "main_question": "First?",
                "transcript": "Q: First?\nA: Yes",
            },
            ExhaustedModel(exhausted=False),
            False,
            [
                "<section_description>\nAbout work\n</section_description>",
                "<question_description>\nStop once the reason is clear.\n</question_description>",
                "<main_question>\nFirst?\n</main_question>",
                "<transcript>\nQ: First?\nA: Yes\n</transcript>",
                '{"exhausted": true or false}',
            ],
        ),
        (
            "is_question_answered",
            {"question": "Second?", "transcript": "Q: First?\nA: Yes"},
            AnsweredQuestionModel(answered=True),
            True,
            [
                "<question>\nSecond?\n</question>",
                "<transcript>\nQ: First?\nA: Yes\n</transcript>",
                '{"answered": true or false}',
            ],
        ),
    ],
)
@pytest.mark.anyio
async def test_each_check_has_its_own_prompt(
    method: str,
    kwargs: dict[str, str],
    reply: BaseModel,
    expected: bool,
    in_prompt: list[str],
):
    agent = ClassificationAgent(model="test", language="EN")
    agent.chat_api = AsyncMock(return_value=reply)

    assert await getattr(agent, method)(**kwargs) is expected

    system, user = agent.chat_api.call_args.args[0]
    assert system["role"] == "system"
    for text in in_prompt:
        assert text in user["content"]
    assert agent.chat_api.call_args.kwargs == {"response_format": type(reply)}


def test_the_guide_sections_of_the_exhaustion_prompt_are_left_out_when_empty():
    agent = ClassificationAgent(model="test", language="EN")

    prompt = agent.prompts.generate_exhausted_prompt(
        section_description="",
        question_description="",
        main_question="First?",
        transcript="Q: First?\nA: Yes",
    )

    assert "<section_description>" not in prompt
    assert "<question_description>" not in prompt


# ── Side by side ────────────────────────────────────────────────────────────


def _waits_for(*others: asyncio.Event, started: asyncio.Event, result):
    """A check that only finishes once `others` have started too: run one
    after the other, it times out."""

    async def check(*args, **kwargs):
        started.set()
        for other in others:
            await asyncio.wait_for(other.wait(), timeout=1)
        return result

    return AsyncMock(side_effect=check)


@pytest.mark.anyio
async def test_refusal_and_exhaustion_are_judged_side_by_side():
    interviewer, question = _probed(max_probes_n=3, check_if_exhausted=True)
    refusal, exhaustion = asyncio.Event(), asyncio.Event()
    interviewer.contains_refusal = _waits_for(exhaustion, started=refusal, result=False)
    interviewer.has_main_question_been_exhausted = _waits_for(
        refusal, started=exhaustion, result=True
    )

    assert await interviewer.can_probe(question, "Section") is False


@pytest.mark.anyio
async def test_open_suggestions_are_judged_alongside_the_checks():
    interviewer, question = _probed(max_probes_n=2, probes=["When?"])
    checks, suggestions = asyncio.Event(), asyncio.Event()
    interviewer.can_probe = _waits_for(suggestions, started=checks, result=False)
    interviewer.unanswered_suggestions = _waits_for(
        checks, started=suggestions, result=["When?"]
    )
    interviewer.generate_probe = AsyncMock()

    await interviewer.probe(question, "Section")

    interviewer.generate_probe.assert_not_awaited()


@pytest.mark.anyio
async def test_the_open_suggestions_judged_alongside_are_the_ones_probed_from():
    interviewer, question = _probed(max_probes_n=2, probes=["When?", "Who?"])
    interviewer.can_probe = AsyncMock(side_effect=[True, False])
    interviewer.unanswered_suggestions = AsyncMock(return_value=["Who?"])
    interviewer.generate_probe = AsyncMock(return_value=None)

    await interviewer.probe(question, "Section")

    assert interviewer.generate_probe.call_args.kwargs["open_probes"] == ["Who?"]


@pytest.mark.anyio
async def test_a_check_that_fails_cancels_the_one_beside_it():
    interviewer, question = _probed(max_probes_n=3, check_if_exhausted=True)
    cancelled = asyncio.Event()

    async def exhaustion(*args) -> bool:
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return True

    interviewer.contains_refusal = AsyncMock(side_effect=UNAVAILABLE)
    interviewer.has_main_question_been_exhausted = AsyncMock(side_effect=exhaustion)

    with pytest.raises(ModelUnavailable):
        await interviewer.can_probe(question, "Section")

    await asyncio.wait_for(cancelled.wait(), timeout=1)


@pytest.mark.anyio
async def test_no_model_is_asked_once_the_probe_limit_is_reached():
    interviewer, question = _probed(max_probes_n=1, probes=["When?"])
    interviewer.contains_refusal = AsyncMock()
    interviewer.unanswered_suggestions = AsyncMock()

    await interviewer.probe(question, "Section")

    interviewer.contains_refusal.assert_not_awaited()
    interviewer.unanswered_suggestions.assert_not_awaited()
