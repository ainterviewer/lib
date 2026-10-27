"""A guide's main question is put differently only to follow on from the
conversation (a segue) or to build on what the respondent already said; what
it asks stays the researchers'."""

from unittest.mock import AsyncMock

import pytest

from ainterviewer.agents.prompts.agent_prompts import ReformulationAgentPrompts
from ainterviewer.agents.reformulation_agent import ReformulationAgent
from ainterviewer.interview_guides.history import HistoryMessage, Turn
from ainterviewer.types import LanguageCode
from tests.fakes import recorded_tasks
from tests.test_condition_branches import Respondent, _interviewer
from tests.test_interview_loop import _plain_guide


def _setup(description: str | None = "Ask about the reason."):
    guide = _plain_guide(description=description, probes=["Why?"])
    interviewer = _interviewer(guide, Respondent({}))
    interviewer.interview_history.add_section("Section")
    interviewer.reformulation_agent.reformulate_question = AsyncMock(
        return_value="So, first?"
    )
    return interviewer, guide.question_sections[0].questions[0]


def _ask(interviewer, text: str, answer: str) -> None:
    history = interviewer.interview_history
    history.add_question(
        question_description="",
        main_question=Turn(question=HistoryMessage(message=text)),
    )
    history.add_answer(HistoryMessage(message=answer))


async def _reformulate(interviewer, question, reason="segue") -> dict:
    await interviewer.reformulate_question(
        question=question, section_description="About work", reason=reason
    )
    return interviewer.reformulation_agent.reformulate_question.call_args.kwargs


# ── What the interview gives the agent ──────────────────────────────────────


@pytest.mark.anyio
async def test_the_agent_reads_the_question_with_its_descriptions():
    interviewer, question = _setup()
    _ask(interviewer, "Earlier?", "Yes")

    kwargs = await _reformulate(interviewer, question)

    # No suggested probes: shown them, the agent folds one into the question.
    assert kwargs == {
        "transcript": "Q: Earlier?\nA: Yes",
        "section_description": "About work",
        "question_description": "Ask about the reason.",
        "question": "First?",
        "reason": "segue",
        "new_section": False,
    }


@pytest.mark.anyio
async def test_the_first_question_of_a_section_is_marked_as_such():
    interviewer, question = _setup(description=None)

    kwargs = await _reformulate(interviewer, question)

    assert kwargs["new_section"] is True
    assert kwargs["question_description"] == ""


@pytest.mark.anyio
async def test_a_section_with_only_skipped_questions_has_shown_nothing_yet():
    interviewer, question = _setup()
    interviewer.interview_history.add_question(
        question_description="",
        main_question=Turn(
            question=HistoryMessage(message="Skipped?", skipped_by_condition=True)
        ),
    )

    assert (await _reformulate(interviewer, question))["new_section"] is True


@pytest.mark.anyio
async def test_the_reformulation_is_logged_with_its_own_model():
    interviewer, question = _setup()
    interviewer.reformulation_agent.model = "reformulation-model"

    await _reformulate(interviewer, question, reason="already_answered")

    [task] = [
        task
        for task in recorded_tasks(interviewer.host)
        if task["task"] == "reformulate_question"
    ]
    assert task["model"] == "reformulation-model"
    assert task["reason"] == "already_answered"
    assert (task["content"], task["response"]) == ("First?", "So, first?")


# ── The prompt ──────────────────────────────────────────────────────────────


def _prompt(
    reason: str,
    lang: LanguageCode = "EN",
    section_description: str = "About work",
    question_description: str = "Ask about the reason.",
    new_section: bool = False,
) -> str:
    return ReformulationAgentPrompts(lang=lang).generate_reformulation_prompt(
        transcript="Q: Earlier?\nA: Yes",
        section_description=section_description,
        question_description=question_description,
        question="Why did you [...]?",
        reason=reason,
        new_section=new_section,
    )


def test_a_segue_bridges_and_keeps_the_question():
    prompt = _prompt("segue")

    assert "<question>\nWhy did you [...]?\n</question>" in prompt
    assert (
        "<question_description>\nAsk about the reason.\n</question_description>"
        in prompt
    )
    assert "<transcript>\nQ: Earlier?\nA: Yes\n</transcript>" in prompt
    assert "open with a short bridge" in prompt
    assert "ask the question as it is" in prompt
    assert "Keep the question as the researchers wrote it" in prompt
    assert "builds on what they said" not in prompt
    # The rules for either reason.
    assert "Keep its kind: a yes/no question stays one" in prompt
    assert "Never comment on the respondent's answers" in prompt
    assert prompt.endswith("Reply with the question to ask and nothing else.")


def test_an_answered_question_builds_on_what_was_said():
    prompt = _prompt("already_answered")

    assert "builds on what they said" in prompt
    assert "open with a short bridge" not in prompt
    assert "Keep its kind: a yes/no question stays one" in prompt


def test_empty_descriptions_are_left_out_and_a_new_section_is_said():
    prompt = _prompt("segue", section_description="", question_description="")
    assert "<question_description>" not in prompt
    assert "<section_description>" not in prompt

    prompt = _prompt("segue", new_section=True)
    assert "it belongs to, which starts with this question:" in prompt


def test_a_translated_interview_asks_in_its_language():
    assert "conducted in Danish" in _prompt("segue", lang="DA")
    assert "conducted in" not in _prompt("segue")


def test_the_agent_puts_the_system_prompt_first():
    agent = ReformulationAgent(model="test", language="EN")
    assert "follows on from the conversation" in agent.messages[0]["content"]
