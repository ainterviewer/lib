"""The checks the interview asks the classification agent for -- a refusal,
an exhausted question, an already answered one -- each with its own prompt."""

from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel

from ainterviewer.agents.classification_agent import (
    AnsweredQuestionModel,
    ClassificationAgent,
    ExhaustedModel,
    RefusalModel,
)
from ainterviewer.interview_guides.history import HistoryMessage, Turn
from tests.test_condition_branches import Respondent, _interviewer
from tests.test_interview_loop import _plain_guide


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
            ['"First?"', "Q: Why?\nA: Pass", '{"refused": true or false}'],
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
                "Section of the interview: About work",
                '"""\nStop once the reason is clear.\n"""',
                '"First?"',
                "Q: First?\nA: Yes",
                '{"exhausted": true or false}',
            ],
        ),
        (
            "is_question_answered",
            {"question": "Second?", "transcript": "Q: First?\nA: Yes"},
            AnsweredQuestionModel(answered=True),
            True,
            ['"Second?"', "Q: First?\nA: Yes", '{"answered": true or false}'],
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

    assert "Section of the interview" not in prompt
    assert "What the interview guide says" not in prompt
