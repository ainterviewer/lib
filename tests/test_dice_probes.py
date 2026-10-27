"""The DICE strategies' probes are never asked, but stored for evaluation."""

from unittest.mock import AsyncMock

import pytest

from ainterviewer.agents.types import ProbingStrategy
from tests.fakes import recorded_tasks
from tests.test_probe_steering import _generate, _setup

DICE = {
    ProbingStrategy.DICE_MASTER_TO_ONE_PROBE: "generate_master_to_one_probe",
    ProbingStrategy.DICE_ENSEMBLE_TO_MASTER_PROBE: "generate_ensemble_to_master_probe",
    ProbingStrategy.DICE_MASTER_TO_ENSEMBLE_TO_ONE_PROBE: (
        "generate_master_to_ensemble_to_one_probe"
    ),
}


def _with_dice(strategies):
    interviewer, question = _setup()
    interviewer.config.probing_strategy = {ProbingStrategy.STANDARD, *strategies}
    for strategy, generate in DICE.items():
        setattr(
            interviewer.probing_agent,
            generate,
            AsyncMock(return_value=f"{strategy} probe?"),
        )
    return interviewer, question


def _dice_tasks(interviewer) -> list[dict]:
    return [
        task
        for task in recorded_tasks(interviewer.host)
        if task["task"] == "dice_probe"
    ]


@pytest.mark.anyio
async def test_each_dice_probe_is_stored_beside_the_one_asked():
    interviewer, question = _with_dice(DICE)

    assert await _generate(interviewer, question) == "Own probe?"

    tasks = _dice_tasks(interviewer)
    assert {task["reason"]: task["response"] for task in tasks} == {
        strategy: f"{strategy} probe?" for strategy in DICE
    }
    # Under the message id the standard probe is asked as, to pair them.
    asked_as = interviewer.interview_history.current_message_id + 1
    assert {task["message_id"] for task in tasks} == {asked_as}


@pytest.mark.anyio
async def test_only_the_configured_strategies_run():
    strategy = ProbingStrategy.DICE_MASTER_TO_ONE_PROBE
    interviewer, question = _with_dice({strategy})

    await _generate(interviewer, question)

    assert [task["reason"] for task in _dice_tasks(interviewer)] == [strategy]
    for other, generate in DICE.items():
        if other != strategy:
            getattr(interviewer.probing_agent, generate).assert_not_awaited()


@pytest.mark.anyio
async def test_no_dice_tasks_by_default():
    interviewer, question = _setup()

    await _generate(interviewer, question)

    assert not _dice_tasks(interviewer)
