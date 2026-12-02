"""The interview loop's own bookkeeping: what a question is asked with, and
what a resumed interview does with the question it stopped at."""

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest

from ainterviewer.exceptions import EndInterviewCondition
from ainterviewer.interview_guides import Image, InterviewGuide, TimedMessage
from ainterviewer.interview_guides.history import HistoryMessage, Turn
from ainterviewer.types import MessageRole
from tests.test_condition_branches import SKIP, Respondent, _interviewer, _reads
from tests.test_history import StoredMessage


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr("ainterviewer.interview.asyncio.sleep", AsyncMock())


# ── References ──────────────────────────────────────────────────────────────

NAME, PLACE, GREETING = (uuid.uuid4() for _ in range(3))


def _referencing_guide(main_question: str, references: list[dict]) -> InterviewGuide:
    return InterviewGuide.model_validate(
        {
            "framing": "Framing",
            "question_sections": [
                {
                    "description": "Section",
                    "questions": [
                        {"id": NAME, "main_question": "Name?", "max_probes_n": 0},
                        {"id": PLACE, "main_question": "Place?", "max_probes_n": 0},
                        {
                            "id": GREETING,
                            "main_question": main_question,
                            "max_probes_n": 0,
                            "references": references,
                        },
                    ],
                }
            ],
        }
    )


@pytest.mark.anyio
async def test_reference_fills_in_the_answer():
    guide = _referencing_guide(
        "Hi {}!", [{"question_id": NAME, "question_index": (0, 0)}]
    )
    respondent = Respondent({"Name?": ["Ann"], "Place?": ["Aarhus"], "Hi Ann!": ["Hi"]})

    await _interviewer(guide, respondent).handle_sections()

    assert respondent.asked[-1] == "Hi Ann!"


@pytest.mark.anyio
async def test_references_fill_in_their_answers_in_order():
    guide = _referencing_guide(
        "{} from {}?",
        [
            {"question_id": NAME, "question_index": (0, 0)},
            {"question_id": PLACE, "question_index": (0, 1)},
        ],
    )
    respondent = Respondent(
        {"Name?": ["Ann"], "Place?": ["Aarhus"], "Ann from Aarhus?": ["Yes"]}
    )

    await _interviewer(guide, respondent).handle_sections()

    assert respondent.asked[-1] == "Ann from Aarhus?"


# ── Resuming at a question with a rule on its own answer ─────────────────────

CONSENT, NEXT = uuid.uuid4(), uuid.uuid4()


def _consent_guide(action: str) -> InterviewGuide:
    return InterviewGuide.model_validate(
        {
            "framing": "Framing",
            "question_sections": [
                {
                    "description": "Consent",
                    "questions": [
                        {
                            "id": CONSENT,
                            "main_question": "Consent?",
                            "survey_item": {"type": "radio", "options": ["Ja", "Nej"]},
                            "conditions": [
                                {
                                    "action": action,
                                    "blocks": [_reads(CONSENT, (0, 0), "Nej")],
                                }
                            ],
                        },
                        {"id": NEXT, "main_question": "Next?", "max_probes_n": 0},
                    ],
                }
            ],
        }
    )


def _resumed(guide: InterviewGuide, answers: dict[str, list[str]]):
    respondent = Respondent(answers)
    # The question was shown in the earlier session.
    respondent.asked.append("Consent?")
    return _interviewer(guide, respondent), respondent


ASKED = StoredMessage("Consent?", MessageRole.ASSISTANT)
ANSWERED = [ASKED, StoredMessage("Nej", MessageRole.USER)]


@pytest.mark.anyio
async def test_rule_on_the_pending_answer_is_checked():
    interviewer, _ = _resumed(_consent_guide("end_interview"), {"Consent?": ["Nej"]})

    with pytest.raises(EndInterviewCondition):
        await interviewer.process_history([ASKED])


@pytest.mark.anyio
async def test_rule_on_an_answer_given_before_the_break_is_checked():
    interviewer, _ = _resumed(_consent_guide("end_interview"), {})

    with pytest.raises(EndInterviewCondition):
        await interviewer.process_history(ANSWERED)


@pytest.mark.anyio
async def test_rule_that_does_not_fire_carries_on():
    interviewer, respondent = _resumed(
        _consent_guide("end_interview"), {"Consent?": ["Ja"], "Next?": ["Sure"]}
    )

    await interviewer.process_history([ASKED])
    await interviewer.handle_sections()

    assert respondent.asked == ["Consent?", "Next?"]


@pytest.mark.anyio
async def test_skip_on_the_pending_answer_does_not_duplicate_the_question():
    interviewer, respondent = _resumed(
        _consent_guide("skip_question"), {"Next?": ["Sure"]}
    )

    await interviewer.process_history(ANSWERED)
    await interviewer.handle_sections()

    history = interviewer.interview_history
    assert len(history.sections) == 1
    assert [q.main_question.question.message for q in history[0].questions] == [
        "Consent?",
        "Next?",
    ]
    assert respondent.asked == ["Consent?", "Next?"]


# ── A rule that skips probes before its question is asked ────────────────────

FIRST, SECOND, THIRD = (uuid.uuid4() for _ in range(3))


@pytest.mark.anyio
async def test_skip_probes_before_the_question_still_asks_it():
    radio = {"type": "radio", "options": ["Ja", "Nej"]}
    guide = InterviewGuide.model_validate(
        {
            "framing": "Framing",
            "question_sections": [
                {
                    "description": "Section",
                    "questions": [
                        {"id": FIRST, "main_question": "First?", "survey_item": radio},
                        {
                            "id": SECOND,
                            "main_question": "Second?",
                            "max_probes_n": 2,
                            "conditions": [
                                {
                                    "action": "skip_probes",
                                    "blocks": [_reads(FIRST, (0, 0), "Ja")],
                                }
                            ],
                        },
                        {"id": THIRD, "main_question": "Third?", "survey_item": radio},
                    ],
                }
            ],
        }
    )
    respondent = Respondent(
        {"First?": ["Ja"], "Second?": ["Because"], "Third?": ["Nej"]}
    )
    interviewer = _interviewer(guide, respondent)
    probed = []

    async def probe(question, section_description):
        probed.append(question.main_question)

    interviewer.probe = probe

    await interviewer.handle_sections()

    assert respondent.asked == ["First?", "Second?", "Third?"]
    assert probed == []
    # Every question keeps the index it has in the guide.
    assert [
        q.main_question.question.message
        for q in interviewer.interview_history[0].questions
    ] == ["First?", "Second?", "Third?"]


def _skip_probes_guide() -> InterviewGuide:
    radio = {"type": "radio", "options": ["Ja", "Nej"]}
    return InterviewGuide.model_validate(
        {
            "framing": "Framing",
            "question_sections": [
                {
                    "description": "Section",
                    "questions": [
                        {"id": FIRST, "main_question": "First?", "survey_item": radio},
                        {
                            "id": SECOND,
                            "main_question": "Second?",
                            "max_probes_n": 2,
                            "conditions": [
                                {
                                    "action": "skip_probes",
                                    "blocks": [_reads(FIRST, (0, 0), "Ja")],
                                }
                            ],
                        },
                    ],
                }
            ],
        }
    )


async def _resumed_at_second(first_answer: str) -> list[str]:
    respondent = Respondent({"Second?": ["Because"]})
    # Shown in the earlier session.
    respondent.asked.extend(["First?", "Second?"])
    interviewer = _interviewer(_skip_probes_guide(), respondent)
    probed = []

    async def probe(question, section_description):
        probed.append(question.main_question)

    interviewer.probe = probe

    await interviewer.process_history(
        [
            StoredMessage("First?", MessageRole.ASSISTANT),
            StoredMessage(first_answer, MessageRole.USER),
            StoredMessage("Second?", MessageRole.ASSISTANT, main_question=1),
        ]
    )

    return probed


@pytest.mark.anyio
async def test_skip_probes_before_the_question_holds_on_resume():
    assert await _resumed_at_second("Ja") == []


@pytest.mark.anyio
async def test_skip_probes_that_did_not_fire_still_probes_on_resume():
    assert await _resumed_at_second("Nej") == ["Second?"]


# ── Several conditions on one question ───────────────────────────────────────────────────────────────────────────────

AFTER = uuid.uuid4()


def _condition(action: str, *blocks: dict) -> dict:
    return {"action": action, "blocks": list(blocks)}


def _several_conditions_guide(*conditions: dict) -> InterviewGuide:
    """FIRST, then SECOND carrying `conditions`, then THIRD; AFTER in a section of
    its own, to show where a skipped section resumes."""
    radio = {"type": "radio", "options": ["Ja", "Nej"]}
    return InterviewGuide.model_validate(
        {
            "framing": "Framing",
            "question_sections": [
                {
                    "description": "Section",
                    "questions": [
                        {"id": FIRST, "main_question": "First?", "survey_item": radio},
                        {
                            "id": SECOND,
                            "main_question": "Second?",
                            "max_probes_n": 2,
                            "conditions": list(conditions),
                        },
                        {"id": THIRD, "main_question": "Third?", "survey_item": radio},
                    ],
                },
                {
                    "description": "Next",
                    "questions": [
                        {"id": AFTER, "main_question": "After?", "survey_item": radio}
                    ],
                },
            ],
        }
    )


async def _run_conditions(
    guide: InterviewGuide, answers: dict[str, list[str]]
) -> tuple[list[str], list[str]]:
    """What was asked, and what was probed."""
    respondent = Respondent(answers)
    interviewer = _interviewer(guide, respondent)
    probed = []

    async def probe(question, section_description):
        probed.append(question.main_question)

    interviewer.probe = probe

    await interviewer.handle_sections()

    return respondent.asked, probed


SKIP_SECTION_ON_NEJ = _condition("skip_section", _reads(FIRST, (0, 0), "Nej"))
SKIP_PROBES_ON_JA = _condition("skip_probes", _reads(FIRST, (0, 0), "Ja"))
ANSWERS = {"Second?": ["Because"], "Third?": ["Ja"], "After?": ["Ja"]}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("first", "asked", "probed"),
    [
        ("Ja", ["First?", "Second?", "Third?", "After?"], []),
        ("Nej", ["First?", "After?"], []),
    ],
)
async def test_each_condition_takes_its_own_action(first, asked, probed):
    guide = _several_conditions_guide(SKIP_SECTION_ON_NEJ, SKIP_PROBES_ON_JA)

    assert await _run_conditions(guide, {"First?": [first], **ANSWERS}) == (
        asked,
        probed,
    )


@pytest.mark.anyio
async def test_neither_condition_firing_leaves_the_question_alone():
    guide = _several_conditions_guide(
        _condition("skip_section", _reads(FIRST, (0, 0), "Never")), SKIP_PROBES_ON_JA
    )

    assert await _run_conditions(guide, {"First?": ["Nej"], **ANSWERS}) == (
        ["First?", "Second?", "Third?", "After?"],
        ["Second?"],
    )


@pytest.mark.anyio
@pytest.mark.parametrize("reverse", [False, True])
async def test_the_strongest_action_wins_whatever_the_order(reverse):
    conditions = [
        SKIP_PROBES_ON_JA,
        _condition("skip_section", _reads(FIRST, (0, 0), "Ja")),
    ]
    guide = _several_conditions_guide(
        *(reversed(conditions) if reverse else conditions)
    )

    assert await _run_conditions(guide, {"First?": ["Ja"], **ANSWERS}) == (
        ["First?", "After?"],
        [],
    )


@pytest.mark.anyio
async def test_conditions_before_and_after_the_answer_are_timed_apart():
    # One condition reads an earlier answer and skips probes before SECOND is
    # asked; the other reads SECOND's own answer and skips the rest of the
    # section once it is in.
    guide = _several_conditions_guide(
        SKIP_PROBES_ON_JA, _condition("skip_section", _reads(SECOND, (0, 1), "Stop"))
    )

    assert await _run_conditions(
        guide, {"First?": ["Ja"], "Second?": ["Stop"], "After?": ["Ja"]}
    ) == (["First?", "Second?", "After?"], [])


@pytest.mark.anyio
async def test_a_condition_on_its_own_answer_skipping_the_question_only_ends_it():
    guide = _several_conditions_guide(
        _condition("skip_question", _reads(SECOND, (0, 1), "Stop"))
    )

    asked, probed = await _run_conditions(
        guide,
        {"First?": ["Nej"], "Second?": ["Stop"], "Third?": ["Ja"], "After?": ["Ja"]},
    )

    assert (asked, probed) == (["First?", "Second?", "Third?", "After?"], [])


@pytest.mark.anyio
async def test_every_condition_due_is_written_down():
    guide = _several_conditions_guide(SKIP_SECTION_ON_NEJ, SKIP_PROBES_ON_JA)
    respondent = Respondent({"First?": ["Ja"], **ANSWERS})
    db = MagicMock()
    interviewer = _interviewer(guide, respondent, db=db)
    interviewer.probe = AsyncMock()

    await interviewer.handle_sections()

    evaluations = [
        (json.loads(call.kwargs["content"])["action"], call.kwargs["response"])
        for call in db.insert_task.call_args_list
        if call.kwargs.get("task") == "evaluate_condition"
    ]
    assert evaluations == [("skip_section", "False"), ("skip_probes", "True")]


@pytest.mark.anyio
@pytest.mark.parametrize(("first", "probed"), [("Ja", []), ("Nej", ["Second?"])])
async def test_skip_probes_among_other_conditions_holds_on_resume(first, probed):
    guide = _several_conditions_guide(
        _condition("skip_section", _reads(FIRST, (0, 0), "Never")), SKIP_PROBES_ON_JA
    )
    respondent = Respondent({"Second?": ["Because"], "Third?": ["Ja"]})
    respondent.asked.extend(["First?", "Second?"])
    interviewer = _interviewer(guide, respondent)
    seen = []

    async def probe(question, section_description):
        seen.append(question.main_question)

    interviewer.probe = probe

    await interviewer.process_history(
        [
            StoredMessage("First?", MessageRole.ASSISTANT),
            StoredMessage(first, MessageRole.USER),
            StoredMessage("Second?", MessageRole.ASSISTANT, main_question=1),
        ]
    )

    assert seen == probed


# ── check_if_answered ───────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_already_answered_is_checked_from_the_second_question_on():
    guide = InterviewGuide.model_validate(
        {
            "framing": "Framing",
            "question_sections": [
                {
                    "description": "Section",
                    "questions": [
                        {
                            "main_question": f"Q{i}?",
                            "max_probes_n": 0,
                            "check_if_answered": True,
                        }
                        for i in range(3)
                    ],
                }
            ],
        }
    )
    respondent = Respondent({f"Q{i}?": ["a"] for i in range(3)})
    interviewer = _interviewer(guide, respondent)
    checked = []

    async def has_question_been_answered(question):
        checked.append(question)
        return False

    interviewer.has_question_been_answered = has_question_been_answered

    await interviewer.handle_sections()

    assert checked == ["Q1?", "Q2?"]


# ── Resuming where nothing is owed ──────────────────────────────────────────


def _plain_guide(**first) -> InterviewGuide:
    return InterviewGuide.model_validate(
        {
            "framing": "Framing",
            "question_sections": [
                {
                    "description": "Section",
                    "questions": [
                        {"main_question": "First?", **first},
                        {"main_question": "Second?", "max_probes_n": 0},
                    ],
                }
            ],
        }
    )


async def _resume(guide: InterviewGuide, stored: list[StoredMessage]):
    respondent = Respondent({"Second?": ["a"]})
    interviewer = _interviewer(guide, respondent)
    probed = []

    async def probe(question, section_description):
        probed.append(question.main_question)

    interviewer.probe = probe

    await interviewer.process_history(stored)
    await interviewer.handle_sections()

    return interviewer, respondent, probed


FIRST_ASKED = StoredMessage("First?", MessageRole.ASSISTANT)


@pytest.mark.anyio
async def test_resume_after_a_question_skipped_by_a_condition():
    _, respondent, probed = await _resume(
        _plain_guide(),
        [StoredMessage("First?", MessageRole.ASSISTANT, skipped_by_condition=True)],
    )

    # Not waited on: the respondent never saw it.
    assert respondent.asked == ["Second?"]
    assert probed == []


@pytest.mark.anyio
async def test_resume_after_a_message_that_takes_no_answer():
    _, respondent, probed = await _resume(
        _plain_guide(can_answer=False),
        [StoredMessage("First?", MessageRole.ASSISTANT, can_answer=False)],
    )

    assert respondent.asked == ["Second?"]
    assert probed == []


@pytest.mark.anyio
async def test_resume_after_the_respondent_skipped():
    _, respondent, probed = await _resume(
        _plain_guide(), [FIRST_ASKED, StoredMessage(SKIP, MessageRole.USER)]
    )

    assert respondent.asked == ["Second?"]
    assert probed == []


@pytest.mark.anyio
async def test_resume_after_a_timed_message():
    timed = StoredMessage(
        "Halfway",
        MessageRole.ASSISTANT,
        section=None,
        main_question=None,
        timed_message_id=uuid.uuid4(),
    )
    interviewer, respondent, _ = await _resume(
        _plain_guide(), [FIRST_ASKED, StoredMessage("a", MessageRole.USER), timed]
    )

    assert respondent.asked == ["Second?"]
    assert len(interviewer.interview_history.timed_messages) == 1


@pytest.mark.anyio
async def test_resume_after_a_timed_message_before_any_question():
    timed = StoredMessage(
        "Hello",
        MessageRole.ASSISTANT,
        section=None,
        main_question=None,
        timed_message_id=uuid.uuid4(),
    )
    respondent = Respondent({"First?": ["a"], "Second?": ["a"]})
    interviewer = _interviewer(_plain_guide(max_probes_n=0), respondent)

    await interviewer.process_history([timed])
    await interviewer.handle_sections()

    assert respondent.asked == ["First?", "Second?"]


@pytest.mark.anyio
async def test_resume_does_not_probe_a_question_without_probing():
    _, respondent, probed = await _resume(
        _plain_guide(max_probes_n=None),
        [FIRST_ASKED, StoredMessage("a", MessageRole.USER)],
    )

    assert respondent.asked == ["Second?"]
    assert probed == []


@pytest.mark.anyio
async def test_resume_probes_a_question_with_probing():
    _, _, probed = await _resume(
        _plain_guide(max_probes_n=2),
        [FIRST_ASKED, StoredMessage("a", MessageRole.USER)],
    )

    assert probed == ["First?"]


# ── Timed messages ──────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_timed_message_counts_time_from_earlier_sessions():
    guide = _plain_guide(max_probes_n=0)
    guide.timed_messages = [TimedMessage(message="Halfway", time=150)]
    respondent = Respondent({"First?": ["a"], "Second?": ["a"]})
    interviewer = _interviewer(guide, respondent, previous_time_spent=100)
    # 60 seconds into this session, 160 into the interview.
    interviewer.interview_started = datetime.now(UTC) - timedelta(seconds=60)

    await interviewer.handle_sections()

    assert [m.message for m in interviewer.interview_history.timed_messages] == [
        "Halfway"
    ]


def _stored_rows(interviewer) -> list[StoredMessage]:
    """What the interviewer wrote to the database, as a resume reads it."""
    fields = (
        "section",
        "main_question",
        "sub_question",
        "timed_message_id",
        "can_answer",
        "skipped_by_condition",
        "suggested_probe",
    )
    rows = []
    for call in interviewer.db.insert_message.call_args_list:
        kwargs = call.kwargs
        rows.append(
            StoredMessage(
                kwargs["content"],
                kwargs["role"],
                **{field: kwargs[field] for field in fields if field in kwargs},
            )
        )
    return rows


@pytest.mark.anyio
async def test_session_cancelled_after_a_timed_message_resumes_at_the_probe(
    monkeypatch,
):
    async def sleep(seconds):
        # The pause that lets a timed message be read before what follows: a
        # reconnect cancels the old session while it waits.
        if seconds == 2.5:
            raise asyncio.CancelledError

    monkeypatch.setattr("ainterviewer.interview.asyncio.sleep", sleep)

    guide = _plain_guide(max_probes_n=2)
    respondent = Respondent({"First?": ["a"]})
    interviewer = _interviewer(guide, respondent)
    interviewer.interview_started = datetime.now(UTC) - timedelta(seconds=60)

    async def generate_probe(
        section_description, question, transcript, open_probes=None
    ):
        # Falls due between the main question and its first probe.
        guide.timed_messages = [TimedMessage(message="Halfway", time=30)]
        return "Why?"

    interviewer.generate_probe = generate_probe

    with pytest.raises(asyncio.CancelledError):
        await interviewer.handle_sections()

    # The probe was never sent, but it was stored with the timed message.
    assert respondent.asked == ["First?", "Halfway"]
    stored = _stored_rows(interviewer)
    assert [(row.content, row.timed_message_id is not None) for row in stored[-2:]] == [
        ("Halfway", True),
        ("Why?", False),
    ]

    resumed_respondent = Respondent({"Why?": ["Because"]})
    # Replayed from the stored history on reconnect.
    resumed_respondent.asked.extend(["First?", "Why?"])
    resumed = _interviewer(_plain_guide(max_probes_n=2), resumed_respondent)
    probed = []

    async def probe(question, section_description):
        probed.append(question.main_question)

    resumed.probe = probe

    await resumed.process_history(stored)

    # The probe is answered, and probing goes on with the budget left.
    assert resumed_respondent.answers["Why?"] == []
    assert probed == ["First?"]


def _timed_guide(*timed: TimedMessage, **guide) -> InterviewGuide:
    plain = _plain_guide(max_probes_n=0)
    return plain.model_copy(update={"timed_messages": list(timed), **guide})


def _overdue(interviewer, seconds: int = 60):
    interviewer.interview_started = datetime.now(UTC) - timedelta(seconds=seconds)


@pytest.mark.anyio
async def test_timed_messages_go_out_earliest_first():
    later = TimedMessage(message="Later", time=20)
    earlier = TimedMessage(message="Earlier", time=10)
    respondent = Respondent({"First?": ["a"], "Second?": ["a"]})
    interviewer = _interviewer(_timed_guide(later, earlier), respondent)
    _overdue(interviewer)

    await interviewer.handle_sections()

    assert respondent.asked == ["Earlier", "Later", "First?", "Second?"]


@pytest.mark.anyio
async def test_timed_message_is_stored_with_its_id_and_sent_as_a_modal():
    timed = TimedMessage(message="Halfway", time=10, as_modal=True)
    respondent = Respondent({"First?": ["a"], "Second?": ["a"]})
    interviewer = _interviewer(_timed_guide(timed), respondent)
    _overdue(interviewer)

    await interviewer.handle_sections()

    frame = respondent.frames[0]
    assert (frame.content, frame.as_modal) == ("Halfway", True)
    assert not any(frame.as_modal for frame in respondent.frames[1:])
    row = _stored_rows(interviewer)[0]
    assert row.timed_message_id == timed.id


@pytest.mark.anyio
async def test_timed_message_leaves_the_guide_untouched():
    # The guide is saved back whenever a section or question is generated, so
    # sending one must not take it off the guide or fill its variables in.
    timed = TimedMessage(message="Hi {{ interview_id }}", time=10)
    guide = _timed_guide(timed)
    respondent = Respondent({"First?": ["a"], "Second?": ["a"]})
    interviewer = _interviewer(guide, respondent)
    _overdue(interviewer)

    await interviewer.handle_sections()

    assert guide.timed_messages == [timed]
    assert timed.message == "Hi {{ interview_id }}"
    assert respondent.asked[0] == f"Hi {interviewer.interview_id}"


@pytest.mark.anyio
async def test_resume_does_not_send_a_stored_timed_message_again():
    timed = TimedMessage(message="Halfway", time=10)
    stored = [
        FIRST_ASKED,
        StoredMessage("a", MessageRole.USER),
        StoredMessage(
            "Halfway",
            MessageRole.ASSISTANT,
            section=None,
            main_question=None,
            timed_message_id=timed.id,
        ),
    ]
    respondent = Respondent({"Second?": ["a"]})
    # The time spent was never written: the earlier session was killed.
    interviewer = _interviewer(_timed_guide(timed), respondent, previous_time_spent=0)
    _overdue(interviewer)

    await interviewer.process_history(stored)
    await interviewer.handle_sections()

    assert respondent.asked == ["Second?"]


@pytest.mark.anyio
async def test_resume_sends_a_timed_message_that_fell_due_but_was_never_sent():
    # Due at 10s, but the earlier session ended 20s in, before another
    # question went out with it.
    timed = TimedMessage(message="Halfway", time=10)
    respondent = Respondent({"Second?": ["a"]})
    interviewer = _interviewer(_timed_guide(timed), respondent, previous_time_spent=20)

    await interviewer.process_history(
        [FIRST_ASKED, StoredMessage("a", MessageRole.USER)]
    )
    await interviewer.handle_sections()

    assert respondent.asked == ["Halfway", "Second?"]


@pytest.mark.anyio
async def test_timed_message_due_during_the_last_answer_goes_out_before_the_outro():
    timed = TimedMessage(message="Halfway", time=30)

    class Slow(Respondent):
        async def receive_message(self, message_id: int, message_type=None):
            # The answer to the last question takes the interview past 30s.
            if self.asked[-1] == "Second?":
                _overdue(interviewer)
            return await super().receive_message(message_id, message_type)

    respondent = Slow({"First?": ["a"], "Second?": ["a"]})
    interviewer = _interviewer(_timed_guide(timed, outro="Bye"), respondent)

    await interviewer.interview()

    assert respondent.asked == ["First?", "Second?", "Halfway", "Bye"]


def test_timed_message_ids_must_be_unique():
    timed = TimedMessage(message="Halfway", time=10)
    with pytest.raises(ValueError, match="Duplicate timed message id"):
        InterviewGuide(timed_messages=[timed, timed.model_copy()])


# ── Exhaustion ──────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_exhaustion_is_judged_with_the_section_description():
    guide = _plain_guide()
    interviewer = _interviewer(guide, Respondent({}))
    question = guide.question_sections[0].questions[0]
    question.description = "About the first"
    history = interviewer.interview_history
    history.add_section("Section")
    history.add_question(
        question_description="About the first",
        main_question=Turn(question=HistoryMessage(message="First?")),
    )
    history.add_answer(HistoryMessage(message="Yes"))
    judge = interviewer.classification_agent.is_question_exhausted = AsyncMock(
        return_value=False
    )

    await interviewer.has_main_question_been_exhausted(question, "The section")

    # The description is given on its own, not repeated in the transcript.
    assert judge.call_args.kwargs == {
        "section_description": "The section",
        "question_description": "About the first",
        "main_question": "First?",
        "transcript": "Q: First?\nA: Yes",
    }


# ── Images ──────────────────────────────────────────────────────────────────


@pytest.mark.anyio
async def test_an_image_goes_out_by_name_only():
    """The library reads no image: the message names it and the application
    serves it. Data an older guide still holds is dropped on load."""
    guide = InterviewGuide.model_validate(
        {
            "framing": "Framing",
            "question_sections": [
                {
                    "description": "Section",
                    "questions": [
                        {
                            "main_question": "What do you see?",
                            "max_probes_n": 0,
                            "image": {
                                "name": "photo.png",
                                "data": "data:image/png;base64,AAAA",
                                "description": "A photo",
                                "alt": "A photo",
                            },
                        }
                    ],
                }
            ],
        }
    )
    respondent = Respondent({"What do you see?": ["A cat"]})
    db = MagicMock()

    await _interviewer(guide, respondent, db).handle_sections()

    (image,) = [f.image for f in respondent.frames if f.image]
    assert isinstance(image, Image)
    assert image.name == "photo.png"
    assert "data" not in image.model_dump()
    stored = [c.kwargs.get("image") for c in db.insert_message.call_args_list]
    assert [i.name for i in stored if i] == ["photo.png"]


# ── Section and question ids ────────────────────────────────────────────────


@pytest.mark.anyio
async def test_every_row_stores_the_ids_of_the_question_at_its_place():
    guide = _plain_guide(max_probes_n=0)
    # The copy as a shuffle left it: the second question asked first.
    guide.question_sections[0].questions.reverse()
    section = guide.question_sections[0]
    second, first = section.questions
    respondent = Respondent({"First?": ["a"], "Second?": ["b"]})
    db = MagicMock()
    interviewer = _interviewer(guide, respondent, db=db)

    await interviewer.handle_sections()

    stored = [
        (
            call.kwargs["content"],
            call.kwargs.get("section_id"),
            call.kwargs.get("question_id"),
        )
        for call in db.insert_message.call_args_list
        if call.kwargs.get("main_question") is not None
    ]
    assert stored == [
        ("Second?", section.id, second.id),
        ("b", section.id, second.id),
        ("First?", section.id, first.id),
        ("a", section.id, first.id),
    ]


def test_ids_at_are_none_off_the_guide():
    guide = _plain_guide()
    section = guide.question_sections[0]
    assert guide.ids_at(0, 1) == (section.id, section.questions[1].id)
    assert guide.ids_at(0, None) == (section.id, None)
    assert guide.ids_at(0, 5) == (section.id, None)
    assert guide.ids_at(3, 0) == (None, None)
    assert guide.ids_at(None, None) == (None, None)
