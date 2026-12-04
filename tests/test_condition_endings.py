"""What a respondent is shown last when an end-interview condition ends the
interview: the guide's outro, nothing, or the condition's own message
(`Condition.ending`, `Condition.end_message`)."""

import uuid
from unittest.mock import AsyncMock

import pytest

from ainterviewer.interview_guides import InterviewGuide
from ainterviewer.interview_guides.errors import GuideError
from ainterviewer.interview_guides.localized import LocalizedInterviewGuide
from ainterviewer.types import InterviewEndReason
from tests.test_condition_branches import Respondent, _interviewer, _reads

SECTION = uuid.uuid4()
SCREEN = uuid.uuid4()
NEXT = uuid.uuid4()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("ainterviewer.interview.asyncio.sleep", AsyncMock())


# The same condition in every language: renderings of one source share ids.
ENDS = uuid.uuid4()


def _guide(*conditions: dict, outro: str | None = "Thanks for taking part!") -> dict:
    return {
        "outro": outro,
        "extra_variables": ["panel"],
        "question_sections": [
            {
                "id": SECTION,
                "description": "Screening",
                "questions": [
                    {
                        "id": SCREEN,
                        "main_question": "Do you live here?",
                        "survey_item": {"type": "radio", "options": ["Yes", "No"]},
                        "conditions": list(conditions),
                    },
                    {"id": NEXT, "main_question": "Next?", "max_probes_n": 0},
                ],
            }
        ],
    }


def _ends(ending: str, end_message: str | None = None) -> dict:
    return {
        "id": uuid.uuid4(),
        "action": "end_interview",
        "blocks": [_reads(SCREEN, (0, 0), "No")],
        "ending": ending,
        "end_message": end_message,
    }


async def _run(guide: dict, answer: str = "No") -> Respondent:
    respondent = Respondent({"Do you live here?": [answer], "Next?": ["Sure"]})
    interviewer = _interviewer(InterviewGuide.model_validate(guide), respondent)
    interviewer.referable_values = {"panel": "the panel"}
    await interviewer.interview()
    return respondent


def _outros(respondent: Respondent) -> list[str]:
    return [frame.content for frame in respondent.frames if frame.outro]


@pytest.mark.anyio
async def test_ending_with_the_outro_shows_the_guides_outro():
    respondent = await _run(_guide(_ends("outro")))

    assert _outros(respondent) == ["Thanks for taking part!"]
    assert "Next?" not in respondent.asked


@pytest.mark.anyio
async def test_ending_with_nothing_shows_no_outro():
    respondent = await _run(_guide(_ends("none")))

    assert _outros(respondent) == []
    assert respondent.asked == ["Do you live here?"]


@pytest.mark.anyio
async def test_ending_with_a_message_shows_it_in_place_of_the_outro():
    respondent = await _run(
        _guide(_ends("message", "Sorry, this study is for {{ panel }} only."))
    )

    assert _outros(respondent) == ["Sorry, this study is for the panel only."]
    ended = respondent.host.events[-1]
    assert getattr(ended, "reason", None) == InterviewEndReason.CONDITION


@pytest.mark.anyio
async def test_an_interview_that_is_not_ended_keeps_its_outro():
    respondent = await _run(_guide(_ends("message", "Sorry.")), answer="Yes")

    assert _outros(respondent) == ["Thanks for taking part!"]


@pytest.mark.anyio
async def test_the_first_condition_to_end_the_interview_decides():
    respondent = await _run(
        _guide(
            {"action": "skip_probes", "blocks": [_reads(SCREEN, (0, 0), "No")]},
            _ends("message", "First."),
            _ends("message", "Second."),
        )
    )

    assert _outros(respondent) == ["First."]


def test_a_message_names_only_declared_variables():
    with pytest.raises(ValueError, match="end_message"):
        InterviewGuide.model_validate(_guide(_ends("message", "Hi {{ nobody }}")))


# ── Its text in every language ───────────────────────────────────────────────


def _localized(**ends) -> LocalizedInterviewGuide:
    guides = {
        language: InterviewGuide.model_validate(_guide({**_ends(**end), "id": ENDS}))
        for language, end in ends.items()
    }
    return LocalizedInterviewGuide.from_rendered(guides, structure="EN")


def test_the_message_is_kept_per_language_and_rendered_in_each():
    source = _localized(
        EN={"ending": "message", "end_message": "Sorry."},
        DA={"ending": "message", "end_message": "Beklager."},
    )

    (condition,) = source.question_sections[0].questions[0].conditions
    assert condition.end_message == {"EN": "Sorry.", "DA": "Beklager."}
    rendered = source.render("DA", ["EN"]).question_sections[0].questions[0]
    assert rendered.conditions[0].end_message == "Beklager."
    assert (
        "question_sections[0].questions[0].conditions[0].end_message",
        condition.end_message,
    ) in list(source.texts())


def test_ending_with_a_message_it_lacks_is_an_error_to_fix():
    source = _localized(EN={"ending": "message", "end_message": "Sorry."})
    (condition,) = source.question_sections[0].questions[0].conditions
    condition.end_message = {"EN": "  "}

    (error,) = source.missing_end_message_errors()

    assert isinstance(error, GuideError)
    assert error.question_id == SCREEN
    assert error.field == "conditions"


def test_other_endings_need_no_message():
    source = _localized(EN={"ending": "none"})

    assert source.missing_end_message_errors() == []
