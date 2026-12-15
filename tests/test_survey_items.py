import json
from datetime import UTC, date, datetime, time
from typing import get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from ainterviewer.interview_guides.localized import (
    LocalizedSliderItem,
    LocalizedSurveyItem,
)
from ainterviewer.interview_guides.survey_items import (
    CheckboxItem,
    DateItem,
    DatetimeItem,
    GridRow,
    LikertGridItem,
    LikertItem,
    ListItem,
    NumberItem,
    RadioItem,
    RankingItem,
    SliderItem,
    SurveyItem,
    SurveyItemBase,
    TimeItem,
    create_survey_answer_model,
    split_checkbox_answer,
)

# ── RadioItem ────────────────────────────────────────────────────────────────


class TestRadioItem:
    def test_validate_answer_valid(self):
        item = RadioItem(options=["a", "b", "c"])
        assert item.validate_answer("a") is True

    def test_validate_answer_invalid(self):
        item = RadioItem(options=["a", "b", "c"])
        assert item.validate_answer("d") is False

    def test_default_type(self):
        item = RadioItem(options=["x"])
        assert item.type == "radio"

    def test_with_other_default_false(self):
        item = RadioItem(options=["x"])
        assert item.with_other is False


class TestOptionOrder:
    @pytest.mark.parametrize("order", [[0, 0, 1], [0, 1], [0, 1, 3]])
    def test_must_be_a_permutation_of_the_options(self, order):
        with pytest.raises(ValidationError):
            RadioItem(options=["a", "b", "c"], option_order=order)

    def test_survives_json(self):
        item = CheckboxItem(
            options=["a", "b", "c"], shuffle_options=True, option_order=[2, 0, 1]
        )
        assert CheckboxItem.model_validate_json(item.model_dump_json()) == item
        assert item.shown_options == ["c", "a", "b"]


# ── CheckboxItem ─────────────────────────────────────────────────────────────


class TestCheckboxItem:
    def test_validate_answer_valid(self):
        item = CheckboxItem(options=["a", "b", "c"])
        assert item.validate_answer(["a", "b"]) is True

    def test_validate_answer_invalid(self):
        item = CheckboxItem(options=["a", "b", "c"])
        assert item.validate_answer(["a", "d"]) is False

    def test_validate_answer_empty_list(self):
        item = CheckboxItem(options=["a", "b"])
        assert item.validate_answer([]) is True

    def test_default_type(self):
        item = CheckboxItem(options=["x"])
        assert item.type == "checkbox"

    def test_ui_field_not_accepted(self):
        with pytest.raises(ValidationError):
            CheckboxItem(options=["a"], ui="radio")  # ty:ignore[unknown-argument]


# ── LikertItem ───────────────────────────────────────────────────────────────


class TestLikertItem:
    def test_validate_answer_valid(self):
        item = LikertItem(
            options=[
                "Strongly disagree",
                "Disagree",
                "Neutral",
                "Agree",
                "Strongly agree",
            ]
        )
        assert item.validate_answer("Neutral") is True

    def test_validate_answer_invalid(self):
        item = LikertItem(
            options=[
                "Strongly disagree",
                "Disagree",
                "Neutral",
                "Agree",
                "Strongly agree",
            ]
        )
        assert item.validate_answer("Somewhat agree") is False

    def test_ui_default_radio(self):
        item = LikertItem(options=["low", "high"])
        assert item.ui == "radio"

    def test_ui_slider(self):
        item = LikertItem(options=["low", "high"], ui="slider")
        assert item.ui == "slider"

    def test_ui_invalid_value(self):
        with pytest.raises(ValidationError):
            LikertItem(options=["low", "high"], ui="dropdown")  # ty:ignore[invalid-argument-type]


# ── SliderItem ───────────────────────────────────────────────────────────────


class TestSliderItem:
    def test_requires_min_and_max(self):
        with pytest.raises(ValidationError):
            SliderItem()  # ty:ignore[missing-argument]

    def test_min_label_default_none(self):
        item = SliderItem(min=0, max=10)
        assert item.min_label is None

    def test_max_label_default_none(self):
        item = SliderItem(min=0, max=10)
        assert item.max_label is None

    def test_min_label_set(self):
        item = SliderItem(min=0, max=10, min_label="Low")
        assert item.min_label == "Low"

    def test_max_label_set(self):
        item = SliderItem(min=0, max=10, max_label="High")
        assert item.max_label == "High"

    def test_validate_within_range(self):
        item = SliderItem(min=0, max=10, step=1)
        assert item.validate_answer(5) is True

    def test_validate_bounds_inclusive(self):
        # The respondent's slider reaches both ends, so both are answers.
        item = SliderItem(min=0, max=10, step=1)
        assert item.validate_answer(0) is True
        assert item.validate_answer(10) is True

    def test_validate_below_min(self):
        item = SliderItem(min=0, max=10, step=1)
        assert item.validate_answer(-1) is False

    def test_validate_above_max(self):
        item = SliderItem(min=0, max=10, step=1)
        assert item.validate_answer(11) is False

    def test_validate_wrong_step(self):
        item = SliderItem(min=0, max=10, step=2)
        assert item.validate_answer(3) is False

    def test_validate_correct_step(self):
        item = SliderItem(min=0, max=10, step=2)
        assert item.validate_answer(4) is True

    def test_validate_float_step(self):
        item = SliderItem(min=0, max=1, step=0.1)
        assert item.validate_answer(0.3) is True

    def test_validate_no_step_constraint(self):
        item = SliderItem(min=0, max=1000, step=None)
        assert item.validate_answer(999) is True

    @pytest.mark.parametrize("step", [0, -1, 0.0])
    def test_step_not_positive_is_no_step(self, step):
        # A guide could save a step of 0 (typed on the way to 0.5), which
        # divided by zero when an answer was checked against it.
        item = SliderItem(min=0, max=10, step=step)
        assert item.step is None
        assert item.validate_answer(3.7) is True

    def test_localized_step_not_positive_is_no_step(self):
        item = TypeAdapter(LocalizedSurveyItem).validate_python(
            {"type": "slider", "min": 0, "max": 10, "step": 0}
        )
        assert isinstance(item, LocalizedSliderItem)
        assert item.step is None


# ── NumberItem ───────────────────────────────────────────────────────────────


class TestNumberItem:
    def test_validate_within_range(self):
        item = NumberItem(min=1, max=100, step=1)
        assert item.validate_answer(50) is True

    def test_validate_bounds_inclusive(self):
        item = NumberItem(min=1, max=100, step=1)
        assert item.validate_answer(1) is True
        assert item.validate_answer(100) is True

    def test_validate_below_min(self):
        item = NumberItem(min=1, max=100, step=1)
        assert item.validate_answer(0) is False

    def test_validate_above_max(self):
        item = NumberItem(min=1, max=100, step=1)
        assert item.validate_answer(101) is False

    def test_validate_wrong_step(self):
        item = NumberItem(min=0, max=100, step=5)
        assert item.validate_answer(3) is False

    def test_validate_no_constraints(self):
        item = NumberItem(min=None, max=None, step=None)
        assert item.validate_answer(-42) is True

    def test_step_not_positive_is_no_step(self):
        item = NumberItem(min=0, max=100, step=0)
        assert item.step is None
        assert item.validate_answer(3.5) is True


# ── DateItem ─────────────────────────────────────────────────────────────────


class TestDateItem:
    def test_validate_within_range(self):
        item = DateItem(min="2020-01-01", max="2025-12-31")
        assert item.validate_answer("2023-06-15") is True

    def test_validate_bounds_inclusive(self):
        item = DateItem(min="2020-01-01", max="2025-12-31")
        assert item.validate_answer("2020-01-01") is True
        assert item.validate_answer("2025-12-31") is True

    def test_validate_before_min(self):
        item = DateItem(min="2020-01-01", max="2025-12-31")
        assert item.validate_answer("2019-12-31") is False

    def test_validate_after_max(self):
        item = DateItem(min="2020-01-01", max="2025-12-31")
        assert item.validate_answer("2026-01-01") is False

    def test_validate_no_constraints(self):
        item = DateItem()
        assert item.validate_answer("1900-01-01") is True


# ── DatetimeItem ─────────────────────────────────────────────────────────────


class TestDatetimeItem:
    def test_validate_within_range(self):
        item = DatetimeItem(min="2020-01-01T00:00:00", max="2025-12-31T23:59:59")
        assert item.validate_answer("2023-06-15T12:00:00") is True

    def test_validate_bounds_inclusive(self):
        item = DatetimeItem(min="2020-01-01T00:00:00", max="2025-12-31T23:59:59")
        assert item.validate_answer("2020-01-01T00:00:00") is True
        assert item.validate_answer("2025-12-31T23:59:59") is True

    def test_validate_before_min(self):
        item = DatetimeItem(min="2020-01-01T00:00:00", max="2025-12-31T23:59:59")
        assert item.validate_answer("2019-12-31T23:59:59") is False

    def test_validate_after_max(self):
        item = DatetimeItem(min="2020-01-01T00:00:00", max="2025-12-31T23:59:59")
        assert item.validate_answer("2026-01-01T00:00:00") is False

    def test_validate_no_constraints(self):
        item = DatetimeItem()
        assert item.validate_answer("1999-01-01T00:00:00") is True


# ── TimeItem ─────────────────────────────────────────────────────────────────


class TestTimeItem:
    def test_validate_within_range(self):
        item = TimeItem(min="08:00:00", max="17:00:00")
        assert item.validate_answer("12:00:00") is True

    def test_validate_bounds_inclusive(self):
        item = TimeItem(min="08:00:00", max="17:00:00")
        assert item.validate_answer("08:00:00") is True
        assert item.validate_answer("17:00:00") is True

    def test_validate_before_min(self):
        item = TimeItem(min="08:00:00", max="17:00:00")
        assert item.validate_answer("07:59:59") is False

    def test_validate_after_max(self):
        item = TimeItem(min="08:00:00", max="17:00:00")
        assert item.validate_answer("17:00:01") is False

    def test_validate_no_constraints(self):
        item = TimeItem()
        assert item.validate_answer("23:59:59") is True


# ── create_survey_answer_model ───────────────────────────────────────────────


class TestCreateSurveyAnswerModel:
    def test_radio_valid(self):
        item = RadioItem(options=["yes", "no"])
        Model = create_survey_answer_model(item)
        obj = Model(answer="yes")  # ty:ignore[call-non-callable]
        assert obj.answer == "yes"

    def test_radio_invalid(self):
        item = RadioItem(options=["yes", "no"])
        Model = create_survey_answer_model(item)
        with pytest.raises(ValidationError):
            Model(answer="maybe")  # ty:ignore[call-non-callable]

    def test_radio_with_other(self):
        item = RadioItem(options=["yes", "no"], with_other=True)
        Model = create_survey_answer_model(item)
        obj = Model(answer="something else")  # ty:ignore[call-non-callable]
        assert obj.answer == "something else"

    def test_checkbox_valid(self):
        item = CheckboxItem(options=["a", "b", "c"])
        Model = create_survey_answer_model(item)
        obj = Model(answer=["a", "b"])  # ty:ignore[call-non-callable]
        assert obj.answer == ["a", "b"]

    def test_checkbox_invalid(self):
        item = CheckboxItem(options=["a", "b", "c"])
        Model = create_survey_answer_model(item)
        with pytest.raises(ValidationError):
            Model(answer=["a", "d"])  # ty:ignore[call-non-callable]

    def test_checkbox_with_other(self):
        item = CheckboxItem(options=["a", "b"], with_other=True)
        Model = create_survey_answer_model(item)
        obj = Model(answer=["a", "custom"])  # ty:ignore[call-non-callable]
        assert obj.answer == ["a", "custom"]

    def test_likert_valid(self):
        item = LikertItem(options=["low", "mid", "high"])
        Model = create_survey_answer_model(item)
        obj = Model(answer="mid")  # ty:ignore[call-non-callable]
        assert obj.answer == "mid"

    def test_likert_invalid(self):
        item = LikertItem(options=["low", "mid", "high"])
        Model = create_survey_answer_model(item)
        with pytest.raises(ValidationError):
            Model(answer="very high")  # ty:ignore[call-non-callable]

    def test_number_within_range(self):
        item = NumberItem(min=0, max=100)
        Model = create_survey_answer_model(item)
        obj = Model(answer=50)  # ty:ignore[call-non-callable]
        assert obj.answer == 50

    def test_number_below_min(self):
        item = NumberItem(min=0, max=100)
        Model = create_survey_answer_model(item)
        with pytest.raises(ValidationError):
            Model(answer=-1)  # ty:ignore[call-non-callable]

    def test_number_above_max(self):
        item = NumberItem(min=0, max=100)
        Model = create_survey_answer_model(item)
        with pytest.raises(ValidationError):
            Model(answer=101)  # ty:ignore[call-non-callable]

    @pytest.mark.parametrize("required", [True, False])
    def test_number_bounds_reach_the_json_schema(self, required):
        # pydantic wrote bounds on a union as `ge`/`le`, which JSON Schema
        # does not know: a synthetic respondent never saw the range.
        item = NumberItem(min=1000, max=9999, step=None, required=required)
        schema = json.dumps(create_survey_answer_model(item).model_json_schema())
        assert '"minimum": 1000' in schema
        assert '"maximum": 9999' in schema
        assert '"ge"' not in schema and '"le"' not in schema

    def test_slider_endpoints_are_answers(self):
        # A synthetic respondent must be able to pick either end of the
        # scale, as a real one can.
        Model = create_survey_answer_model(SliderItem(min=1, max=5))
        assert Model(answer=1).answer == 1  # ty:ignore[call-non-callable]
        assert Model(answer=5).answer == 5  # ty:ignore[call-non-callable]

    def test_date_endpoints_are_answers(self):
        Model = create_survey_answer_model(DateItem(min="2020-01-01", max="2020-12-31"))
        assert Model(answer="2020-01-01").answer == date(2020, 1, 1)  # ty:ignore[call-non-callable]
        with pytest.raises(ValidationError):
            Model(answer="2021-01-01")  # ty:ignore[call-non-callable]

    def test_slider_within_range(self):
        item = SliderItem(min=1, max=10)
        Model = create_survey_answer_model(item)
        obj = Model(answer=5)  # ty:ignore[call-non-callable]
        assert obj.answer == 5

    def test_date_valid(self):
        item = DateItem(min="2020-01-01", max="2025-12-31")
        Model = create_survey_answer_model(item)
        obj = Model(answer=date(2023, 6, 15))  # ty:ignore[call-non-callable]
        assert obj.answer == date(2023, 6, 15)

    def test_date_out_of_range(self):
        item = DateItem(min="2020-01-01", max="2025-12-31")
        Model = create_survey_answer_model(item)
        with pytest.raises(ValidationError):
            Model(answer=date(2019, 1, 1))  # ty:ignore[call-non-callable]

    def test_datetime_valid(self):
        item = DatetimeItem(
            min="2020-01-01T00:00:00+00:00", max="2025-12-31T23:59:59+00:00"
        )
        Model = create_survey_answer_model(item)
        obj = Model(answer=datetime(2023, 6, 15, 12, 0, 0, tzinfo=UTC))  # ty:ignore[call-non-callable]
        assert obj.answer == datetime(2023, 6, 15, 12, 0, 0, tzinfo=UTC)

    def test_time_valid(self):
        item = TimeItem(min="08:00:00", max="17:00:00")
        Model = create_survey_answer_model(item)
        obj = Model(answer=time(12, 0, 0))  # ty:ignore[call-non-callable]
        assert obj.answer == time(12, 0, 0)

    def test_optional_field_allows_none(self):
        item = RadioItem(options=["yes", "no"], required=False)
        Model = create_survey_answer_model(item)
        obj = Model(answer=None)  # ty:ignore[call-non-callable]
        assert obj.answer is None

    def test_optional_field_defaults_to_none(self):
        item = RadioItem(options=["yes", "no"], required=False)
        Model = create_survey_answer_model(item)
        obj = Model()  # ty:ignore[call-non-callable]
        assert obj.answer is None

    def test_optional_field_allows_value(self):
        item = RadioItem(options=["yes", "no"], required=False)
        Model = create_survey_answer_model(item)
        obj = Model(answer="yes")  # ty:ignore[call-non-callable]
        assert obj.answer == "yes"

    def test_required_field_rejects_none(self):
        item = RadioItem(options=["yes", "no"], required=True)
        Model = create_survey_answer_model(item)
        with pytest.raises(ValidationError):
            Model(answer=None)  # ty:ignore[call-non-callable]


# ── SurveyItem union ─────────────────────────────────────────────────────────


def _union_members(union) -> set[type]:
    # Unwrap `Annotated[A | B | ..., Field(discriminator=...)]`
    return set(get_args(get_args(union)[0]))


def _subclasses(cls: type) -> set[type]:
    direct = set(cls.__subclasses__())
    return direct.union(*(_subclasses(sub) for sub in direct))


class TestSurveyItemUnion:
    def test_discriminator_selects_item(self):
        item = TypeAdapter(SurveyItem).validate_python({"type": "date"})
        assert isinstance(item, DateItem)

    def test_unknown_type_rejected(self):
        with pytest.raises(ValidationError):
            TypeAdapter(SurveyItem).validate_python({"type": "bogus"})

    def test_every_item_is_in_a_union(self):
        # The discriminator only guards members of the unions; a new item that
        # was never added to one would silently be unparseable.
        members = _union_members(SurveyItem) | _union_members(LocalizedSurveyItem)
        # A shared base without a `type` of its own is no item.
        items = {
            cls
            for cls in _subclasses(SurveyItemBase)
            if issubclass(cls, SurveyItemBase) and "type" in cls.model_fields
        }
        assert items <= members


# ── split_checkbox_answer ────────────────────────────────────────────────────


class TestSplitCheckboxAnswer:
    def test_plain_options(self):
        assert split_checkbox_answer("a, b", ["a", "b", "c"]) == ["a", "b"]

    def test_option_with_comma_kept_whole(self):
        options = ["Yes, often", "Yes, rarely", "No"]
        assert split_checkbox_answer("Yes, often, No", options) == [
            "Yes, often",
            "No",
        ]

    def test_longest_option_wins(self):
        # "a" and "a, b" are both options; the answer chose the longer one.
        assert split_checkbox_answer("a, b", ["a", "a, b"]) == ["a, b"]

    def test_write_in_with_commas_is_one_value(self):
        assert split_checkbox_answer("a, red, green and blue", ["a", "b"]) == [
            "a",
            "red, green and blue",
        ]

    def test_matches_case_and_whitespace_insensitively(self):
        assert split_checkbox_answer("YES,  often", ["Yes, often"]) == ["YES,  often"]

    def test_empty_answer(self):
        assert split_checkbox_answer("", ["a"]) == []

    def test_round_trips_the_separator(self):
        from ainterviewer.interview_guides.survey_items import CHECKBOX_SEPARATOR

        options = ["Yes, often", "No", "Maybe, later"]
        chosen = ["Maybe, later", "Yes, often"]
        assert split_checkbox_answer(CHECKBOX_SEPARATOR.join(chosen), options) == chosen


# ── chosen_options ───────────────────────────────────────────────────────────


class TestChosenOptions:
    def test_a_single_choice_comes_back_in_the_items_wording(self):
        item = RadioItem(options=["Yes, often", "No"])
        assert item.chosen_options("  yes,  OFTEN ") == ["Yes, often"]
        assert LikertItem(options=["Agree", "Disagree"]).chosen_options("agree") == [
            "Agree"
        ]

    def test_a_write_in_is_kept_as_written(self):
        item = RadioItem(options=["Yes", "No"], with_other=True)
        assert item.chosen_options("Sometimes") == ["Sometimes"]

    def test_a_checkbox_answer_gives_its_options_then_the_write_in(self):
        item = CheckboxItem(options=["Email", "Chat, voice"], with_other=True)
        assert item.chosen_options("email, Chat,  voice, red, green") == [
            "Email",
            "Chat, voice",
            "red, green",
        ]

    def test_a_ranking_and_a_list_keep_their_order(self):
        ranking = RankingItem(options=["Price", "Quality", "Service"])
        assert ranking.chosen_options(ranking.encode_answer(["Quality", "Price"])) == [
            "Quality",
            "Price",
        ]
        entries = ListItem()
        assert entries.chosen_options(entries.encode_answer(["b", "a"])) == ["b", "a"]

    @pytest.mark.parametrize(
        "item",
        [
            RadioItem(options=["Yes", "No"]),
            CheckboxItem(options=["a", "b"]),
            LikertItem(options=["Agree", "Disagree"]),
            RankingItem(options=["a", "b"]),
            ListItem(),
        ],
    )
    @pytest.mark.parametrize("answer", ["", "   ", "<|noanswer|>", "<|skipquestion|>"])
    def test_a_blank_answer_or_a_control_token_chooses_nothing(self, item, answer):
        assert item.chosen_options(answer) == []

    @pytest.mark.parametrize(
        "item, answer",
        [
            (SliderItem(min=0, max=10), "7"),
            (NumberItem(), "42"),
            (DateItem(), "2026-12-08"),
            (
                LikertGridItem(
                    options=["Agree", "Disagree"], rows=[GridRow(text="Tea")]
                ),
                "{}",
            ),
        ],
    )
    def test_items_answered_by_value_choose_no_options(self, item, answer):
        assert item.chosen_options(answer) == []
