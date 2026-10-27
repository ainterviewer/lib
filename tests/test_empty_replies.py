"""A model that writes nothing (`EmptyReplyError`) is not asked about: where
its text would have been a probe, the probing of the question ends; where it
would have reworded a question, the question is asked as written."""

import json
from unittest.mock import AsyncMock

import pytest

from ainterviewer.agents.types import ProbingStrategy
from ainterviewer.exceptions import (
    EmptyReplyError,
    ModelUnavailable,
    UnavailableReason,
)
from tests.fakes import recorded_tasks
from tests.test_probe_steering import _generate, _setup

EMPTY = EmptyReplyError("m returned no text: finish reason 'length'")


def _tasks(interviewer, task: str) -> list[dict]:
    return [
        recorded
        for recorded in recorded_tasks(interviewer.host)
        if recorded["task"] == task
    ]


@pytest.mark.anyio
async def test_an_empty_probe_ends_the_probing():
    interviewer, question = _setup()
    interviewer.probing_agent.generate_probe = AsyncMock(side_effect=EMPTY)

    assert await _generate(interviewer, question) is None

    [task] = _tasks(interviewer, "generate_probe")
    assert json.loads(task["response"]) == {"error": f"EmptyReplyError: {EMPTY}"}


@pytest.mark.anyio
async def test_a_missing_model_is_raised_rather_than_ending_the_probing():
    interviewer, question = _setup()
    interviewer.probing_agent.generate_probe = AsyncMock(
        side_effect=ModelUnavailable("m", UnavailableReason.BUSY, retry_after=5)
    )

    with pytest.raises(ModelUnavailable):
        await _generate(interviewer, question)
    assert not _tasks(interviewer, "generate_probe")


@pytest.mark.anyio
async def test_an_empty_dice_probe_does_not_stop_the_probing():
    """Their probes are never asked, only stored; the probe asked is the
    standard one."""
    interviewer, question = _setup()
    interviewer.config.probing_strategy = set(ProbingStrategy)
    for generate in (
        "generate_master_to_one_probe",
        "generate_ensemble_to_master_probe",
        "generate_master_to_ensemble_to_one_probe",
    ):
        setattr(interviewer.probing_agent, generate, AsyncMock(side_effect=EMPTY))

    assert await _generate(interviewer, question) == "Own probe?"
    tasks = _tasks(interviewer, "dice_probe")
    assert len(tasks) == 3
    for task in tasks:
        assert json.loads(task["response"]) == {"error": f"EmptyReplyError: {EMPTY}"}


async def _reformulate(interviewer, question):
    return await interviewer.reformulate_question(
        question=question, section_description="Section", reason="segue"
    )


@pytest.mark.anyio
async def test_a_reformulation_is_written_down():
    interviewer, question = _setup()
    interviewer.reformulation_agent.reformulate_question = AsyncMock(
        return_value="And first?"
    )

    assert await _reformulate(interviewer, question) == "And first?"
    [task] = _tasks(interviewer, "reformulate_question")
    assert task["response"] == "And first?"


@pytest.mark.anyio
async def test_an_empty_reformulation_asks_the_question_as_written():
    interviewer, question = _setup()
    interviewer.reformulation_agent.reformulate_question = AsyncMock(side_effect=EMPTY)

    assert await _reformulate(interviewer, question) == question.main_question

    [task] = _tasks(interviewer, "reformulate_question")
    assert task["content"] == question.main_question
    assert json.loads(task["response"]) == {"error": f"EmptyReplyError: {EMPTY}"}


@pytest.mark.anyio
async def test_a_missing_model_is_raised_rather_than_asking_as_written():
    interviewer, question = _setup()
    interviewer.reformulation_agent.reformulate_question = AsyncMock(
        side_effect=ModelUnavailable("m", UnavailableReason.BUSY, retry_after=5)
    )

    with pytest.raises(ModelUnavailable):
        await _reformulate(interviewer, question)
    assert not _tasks(interviewer, "reformulate_question")
