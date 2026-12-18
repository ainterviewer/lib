"""Likert grids: several statements rated on one scale, as one question.

The grid is a survey item like any other -- one question, one answer, probed
like any other question -- so what is tested here is what the item adds: the
answer it takes (JSON keyed by row id), how that answer reads back for people
and models, and its text across languages.
"""

import json
import uuid
from typing import Literal

import pytest

from ainterviewer.interview_guides import (
    GridRow,
    InterviewGuide,
    LikertGridItem,
    LocalizedInterviewGuide,
)
from ainterviewer.interview_guides.conditions import (
    ConditionBlock,
    ConditionEvaluation,
    ConditionEvaluator,
    QuestionContext,
    grid_ratings,
)
from ainterviewer.interview_guides.history import (
    HistoryMessage,
    QuestionHistory,
    Turn,
)
from ainterviewer.interview_guides.localized import LocalizedLikertGridItem
from ainterviewer.interview_guides.survey_items import (
    create_survey_answer_model,
)

SCALE = ["Very dissatisfied", "Dissatisfied", "Neutral", "Satisfied"]
ROWS = [
    GridRow(id=uuid.UUID(int=1), text="Cleanliness"),
    GridRow(id=uuid.UUID(int=2), text="Signage"),
    GridRow(id=uuid.UUID(int=3), text="Food", required=False),
]


def _item() -> LikertGridItem:
    return LikertGridItem(options=SCALE, rows=[row.model_copy() for row in ROWS])


# ── The answer ───────────────────────────────────────────────────────────────


def test_encode_answer_is_json_keyed_by_row_in_row_order_without_blanks():
    item = _item()
    answer = item.encode_answer(
        {ROWS[1].id: "Neutral", str(ROWS[0].id): "Satisfied", ROWS[2].id: None}
    )
    assert json.loads(answer) == {
        str(ROWS[0].id): "Satisfied",
        str(ROWS[1].id): "Neutral",
    }
    assert list(json.loads(answer)) == [str(ROWS[0].id), str(ROWS[1].id)]


def test_parse_answer_round_trips_and_drops_rows_that_no_longer_exist():
    item = _item()
    answer = json.dumps({str(ROWS[0].id): "Satisfied", str(uuid.uuid4()): "Neutral"})
    assert item.parse_answer(answer) == {ROWS[0].id: "Satisfied"}


@pytest.mark.parametrize("answer", ["<|skipquestion|>", "[1, 2]", "", "{"])
def test_parse_answer_reads_anything_else_as_no_ratings(answer):
    assert _item().parse_answer(answer) == {}


def test_describe_answer_reads_as_row_and_option_lines():
    item = _item()
    answer = item.encode_answer({ROWS[0].id: "Satisfied", ROWS[1].id: "Neutral"})
    assert item.describe_answer(answer) == "Cleanliness: Satisfied\nSignage: Neutral"
    assert item.describe_answer("<|skipquestion|>") == "<|skipquestion|>"


def test_validate_answer_needs_every_required_row_and_known_options():
    item = _item()
    one, two, three = (str(row.id) for row in ROWS)
    assert item.validate_answer({one: "Neutral", two: "Satisfied"})
    assert item.validate_answer({one: "Neutral", two: "Satisfied", three: "Neutral"})
    assert not item.validate_answer({one: "Neutral"})
    assert not item.validate_answer({one: "Neutral", two: "Great"})
    assert not item.validate_answer({one: "Neutral", two: "Neutral", "x": "Neutral"})


def test_a_generated_answer_becomes_the_stored_json():
    item = _item()
    model = create_survey_answer_model(item)
    schema = json.dumps(model.model_json_schema())
    assert "Cleanliness" in schema and "Signage" in schema

    response = model.model_validate(
        {"answer": {"row_0": "Satisfied", "row_1": "Neutral"}}
    )
    assert item.parse_answer(item.generated_answer(response.answer)) == {
        ROWS[0].id: "Satisfied",
        ROWS[1].id: "Neutral",
    }


def test_a_generated_answer_must_rate_required_rows():
    model = create_survey_answer_model(_item())
    with pytest.raises(ValueError):
        model.model_validate({"answer": {"row_0": "Satisfied"}})


# ── The history ──────────────────────────────────────────────────────────────


def test_the_transcript_shows_the_ratings_not_the_json():
    item = _item()
    answer = item.encode_answer({ROWS[0].id: "Dissatisfied", ROWS[1].id: "Neutral"})
    question = QuestionHistory(
        description=None,
        main_question=Turn(
            question=HistoryMessage(message="How satisfied were you?"),
            answer=HistoryMessage(message=answer),
            survey_item=item,
        ),
    )
    assert question.transcribe() == (
        "Q: How satisfied were you?\nA: Cleanliness: Dissatisfied\nSignage: Neutral"
    )


# ── The guide ────────────────────────────────────────────────────────────────


def _guide(item: LikertGridItem, **question) -> InterviewGuide:
    return InterviewGuide.model_validate(
        {
            "question_sections": [
                {
                    "description": "Airport",
                    "questions": [
                        {
                            "id": str(uuid.UUID(int=10)),
                            "main_question": "How satisfied were you with…",
                            "survey_item": item.model_dump(mode="json"),
                            **question,
                        },
                        {"main_question": "Anything else?", "max_probes_n": 0},
                    ],
                }
            ]
        }
    )


def test_a_grid_can_be_probed():
    question = _guide(_item(), max_probes_n=2).question_sections[0].questions[0]
    assert question.max_probes_n == 2


def test_a_grid_is_not_probed_by_default():
    assert _guide(_item()).question_sections[0].questions[0].max_probes_n == 0


def _localized() -> LocalizedInterviewGuide:
    english = _guide(_item())
    danish = english.model_copy(deep=True)
    grid = danish.question_sections[0].questions[0].survey_item
    assert isinstance(grid, LikertGridItem)
    grid.options = [f"{option} (DA)" for option in SCALE]
    for row in grid.rows:
        row.text += " (DA)"
    return LocalizedInterviewGuide.from_rendered(
        {"EN": english, "DA": danish}, structure="EN"
    )


def test_rows_keep_their_ids_and_take_text_per_language():
    guide = _localized()
    rendered = guide.render("DA").question_sections[0].questions[0].survey_item
    assert isinstance(rendered, LikertGridItem)
    assert [row.id for row in rendered.rows] == [row.id for row in ROWS]
    assert [row.text for row in rendered.rows] == [
        "Cleanliness (DA)",
        "Signage (DA)",
        "Food (DA)",
    ]
    assert [row.required for row in rendered.rows] == [True, True, False]
    assert rendered.options[0] == "Very dissatisfied (DA)"


def test_untranslated_rows_and_options_are_reported_missing():
    guide = _localized()
    grid = guide.question_sections[0].questions[0].survey_item
    assert isinstance(grid, LocalizedLikertGridItem)
    del grid.rows[1].text["DA"]
    del grid.options[0].text["DA"]
    assert guide.missing("DA") == [
        "question_sections[0].questions[0].survey_item.options[0]",
        "question_sections[0].questions[0].survey_item.rows[1].text",
    ]


def _with_condition(
    row: str | None, *evaluations: dict, trigger_type: str = "match"
) -> dict:
    """The localized guide as data, its second question skipped by a condition
    reading the grid's `row`."""
    data = _localized().model_dump(mode="json")
    data["question_sections"][0]["questions"][1]["conditions"] = [
        {
            "action": "skip_question",
            "blocks": [
                {
                    "question_context": {
                        "question_index": [0, 0],
                        "question_id": str(uuid.UUID(int=10)),
                        "row": row,
                    },
                    "trigger_type": trigger_type,
                    "evaluation": list(evaluations),
                }
            ],
        }
    ]
    return data


def _option_id(data: dict, n: int) -> str:
    return data["question_sections"][0]["questions"][0]["survey_item"]["options"][n][
        "id"
    ]


@pytest.mark.parametrize("row", [str(ROWS[1].id), "any", "every"])
def test_a_condition_reads_a_row_by_option_in_every_language(row):
    data = _with_condition(row)
    data["question_sections"][0]["questions"][1]["conditions"][0]["blocks"][0][
        "evaluation"
    ] = [{"option_id": _option_id(data, 2), "comparison_operator": ">="}]
    guide = LocalizedInterviewGuide.model_validate(data)

    block = guide.render("DA").question_sections[0].questions[1].conditions[0].blocks[0]
    assert str(block.question_context.row) == row
    [evaluation] = block.evaluation
    assert evaluation.trigger_value == "Neutral (DA)"
    assert evaluation.scale == [f"{option} (DA)" for option in SCALE]


def test_a_condition_matching_a_grid_names_a_row():
    data = _with_condition(None, {"trigger_value": "x"})
    with pytest.raises(ValueError, match="without naming a row"):
        LocalizedInterviewGuide.model_validate(data)


def test_a_condition_names_a_row_of_its_grid():
    data = _with_condition(str(uuid.UUID(int=99)), {"trigger_value": "x"})
    with pytest.raises(ValueError, match="not one of the grid"):
        LocalizedInterviewGuide.model_validate(data)


def test_only_a_grid_has_rows():
    data = _with_condition("any", {"trigger_value": "x"})
    context = data["question_sections"][0]["questions"][1]["conditions"][0]["blocks"][
        0
    ]["question_context"]
    # Point the condition at its own question, which is free text.
    context["question_index"] = [0, 1]
    context["question_id"] = data["question_sections"][0]["questions"][1]["id"]
    with pytest.raises(ValueError, match="no Likert grid"):
        LocalizedInterviewGuide.model_validate(data)


def test_a_grid_can_be_classified_whole():
    data = _with_condition(
        None, {"trigger_value": "unhappy with the food"}, trigger_type="classification"
    )
    LocalizedInterviewGuide.model_validate(data)


def test_a_classification_names_no_row():
    data = _with_condition("any", {"trigger_value": "x"}, trigger_type="classification")
    with pytest.raises(ValueError, match="cannot name a row"):
        LocalizedInterviewGuide.model_validate(data)


# ── Reading a row ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (ROWS[0].id, "Dissatisfied"),
        # Left blank: unknown, not a mismatch.
        (ROWS[2].id, None),
        ("any", ["Dissatisfied", "Neutral"]),
        ("every", ["Dissatisfied", "Neutral"]),
        (None, None),
    ],
)
def test_a_block_reads_its_row_or_every_rated_row(row, expected):
    item = _item()
    answer = item.encode_answer({ROWS[1].id: "Neutral", ROWS[0].id: "Dissatisfied"})
    assert grid_ratings(item, answer, row) == expected


def test_no_row_rated_is_unknown_to_any_and_every():
    item = _item()
    assert grid_ratings(item, item.encode_answer({}), "any") is None
    assert grid_ratings(item, item.encode_answer({}), "every") is None


def _block(
    row,
    value: str,
    operator: Literal["==", "<", "<=", ">", ">="] = "==",
    negated: bool = False,
):
    return ConditionBlock(
        question_context=QuestionContext(
            question_index=(0, 0), question_id=uuid.UUID(int=10), row=row
        ),
        evaluation=[
            ConditionEvaluation(
                trigger_value=value,
                comparison_operator=operator,
                scale=None if operator == "==" else SCALE,
            )
        ],
        negated=negated,
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("block", "ratings", "met"),
    [
        (_block("any", "Neutral"), ["Neutral", "Satisfied"], True),
        (_block("any", "Neutral"), ["Satisfied"], False),
        (_block("every", "Neutral"), ["Neutral", "Neutral"], True),
        (_block("every", "Neutral"), ["Neutral", "Satisfied"], False),
        (_block("every", "Neutral", ">="), ["Neutral", "Satisfied"], True),
        (_block("any", "Dissatisfied", "<="), ["Neutral", "Satisfied"], False),
        (_block("every", "Neutral", negated=True), ["Neutral", "Satisfied"], True),
        (_block(ROWS[0].id, "Neutral", "<"), "Dissatisfied", True),
        (_block(ROWS[0].id, "Neutral"), "Dissatisfied", False),
    ],
)
async def test_rows_are_matched_like_a_likert_answer(block, ratings, met):
    assert await ConditionEvaluator().evaluate_block(ratings, block) is met


def test_duplicate_row_ids_are_refused():
    data = _localized().model_dump(mode="json")
    rows = data["question_sections"][0]["questions"][0]["survey_item"]["rows"]
    rows[1]["id"] = rows[0]["id"]
    with pytest.raises(ValueError, match="Duplicate"):
        LocalizedInterviewGuide.model_validate(data)


# ── Row order ────────────────────────────────────────────────────────────────


def _grid_of(guide: InterviewGuide) -> LikertGridItem:
    grid = guide.question_sections[0].questions[0].survey_item
    assert isinstance(grid, LikertGridItem)
    return grid


def test_shuffled_rows_get_an_order_and_keep_their_authored_list():
    guide = _guide(_item().model_copy(update={"shuffle_rows": True}))
    seen = set()
    for _ in range(100):
        guide.shuffle()
        grid = _grid_of(guide)
        assert grid.row_order is not None
        # The answer and analysis read the rows in authored order.
        assert [row.id for row in grid.rows] == [row.id for row in ROWS]
        assert sorted(grid.row_order) == [0, 1, 2]
        assert grid.shown_rows == [grid.rows[n] for n in grid.row_order]
        seen.add(tuple(grid.row_order))
    assert len(seen) > 1


def test_rows_not_asked_to_shuffle_keep_no_order():
    guide = _guide(_item().model_copy(update={"row_order": [2, 0, 1]}))
    guide.shuffle()
    grid = _grid_of(guide)
    assert grid.row_order is None
    assert grid.shown_rows == grid.rows


@pytest.mark.parametrize("order", [[0, 1], [0, 1, 1], [0, 1, 3]])
def test_a_row_order_must_place_each_row_once(order):
    with pytest.raises(ValueError, match="row_order"):
        LikertGridItem(options=SCALE, rows=ROWS, row_order=order)


def test_shuffle_rows_survives_localizing_and_the_drawn_order_does_not():
    english = _guide(_item().model_copy(update={"shuffle_rows": True}))
    english.shuffle()
    assert _grid_of(english).row_order is not None
    guide = LocalizedInterviewGuide.from_rendered({"EN": english}, structure="EN")
    grid = guide.question_sections[0].questions[0].survey_item
    assert isinstance(grid, LocalizedLikertGridItem)
    assert grid.shuffle_rows
    rendered = _grid_of(guide.render("EN"))
    assert rendered.shuffle_rows
    assert rendered.row_order is None
