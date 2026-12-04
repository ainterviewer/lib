# TODO:
# - Consider refactoring:
#   - Question into image, survey items and conditions as separate classes
# - Add SkipJsonSchema to fields that shouldn't be considered in the
# json schema --> This will help when giving the schema to the AI as a response
# model

from __future__ import annotations

import warnings
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from ainterviewer.interview_guides.errors import GuideError
from ainterviewer.interview_guides.questions import Question, QuestionBase
from ainterviewer.interview_guides.references import QuestionIndex
from ainterviewer.interview_guides.sections import (
    SECTION_PROMPT_FIELDS,
    QuestionSection,
)
from ainterviewer.interview_guides.shuffle import shuffle_items
from ainterviewer.interview_guides.variables import (
    BUILTIN_VARIABLES,
    extract_placeholders,
)


class InterviewGuideBase[Q: QuestionBase](BaseModel):
    """A guide for the interviewer to follow during the interview."""

    framing: str = Field(
        "",
        description="A description of the interview and its purpose. Only used by the model.",
    )
    introduction: str | SkipJsonSchema[InterviewMessage] = Field(
        "",
        description="An introduction to the interview. Displayed to the interviewee as the first message. They won't be able to respond to this message, so it must not ask them anything: the first question comes from the first section.",
    )
    question_sections: list[QuestionSection[Q]] = Field(
        default_factory=list,
        description="A list of sections containing questions to ask the interviewee",
    )
    outro: str | SkipJsonSchema[InterviewMessage] | None = Field(
        None,
        description="An outro message for the interview. Displayed to the interviewee as the last message they will see. They will not be able to answer this message, so it must not ask them anything.",
    )
    extra_variables: list[str] = Field(
        default_factory=list,
        description=(
            "Names of variables (beyond the built-in project_id and interview_id) "
            "that this guide expects to be supplied via referable_values at runtime. "
            "Every {{ placeholder }} in user-facing templates must appear here or "
            "be a built-in."
        ),
    )

    @model_validator(mode="after")
    def _validate_template_placeholders(self):
        allowed = BUILTIN_VARIABLES | set(self.extra_variables)
        errors: list[str] = []

        def check(label: str, text: str | None) -> None:
            if not text:
                return
            unknown = extract_placeholders(text) - allowed
            if unknown:
                errors.append(f"{label}: unknown placeholder(s) {sorted(unknown)}")

        intro = self.introduction
        check(
            "introduction",
            intro.message if isinstance(intro, InterviewMessage) else intro,
        )

        outro = self.outro
        check(
            "outro",
            outro.message if isinstance(outro, InterviewMessage) else outro,
        )

        for tm in getattr(self, "timed_messages", None) or []:
            check(f"timed_messages[time={tm.time}]", tm.message)

        for s_idx, section in enumerate(self.question_sections):
            for q_idx, question in enumerate(section.questions):
                check(
                    f"question_sections[{s_idx}].questions[{q_idx}].main_question",
                    question.main_question,
                )
                # A generated guide's questions carry no conditions.
                conditions = getattr(question, "conditions", None) or []
                for c_idx, condition in enumerate(conditions):
                    check(
                        f"question_sections[{s_idx}].questions[{q_idx}]"
                        f".conditions[{c_idx}].end_message",
                        condition.end_message,
                    )

        if errors:
            raise ValueError(
                "Interview guide references undeclared variables. "
                "Add them to `extra_variables` or fix the placeholder.\n  - "
                + "\n  - ".join(errors)
            )
        return self


class TimedMessage(BaseModel):
    """A message that is displayed to the interviewee after a certain amount of time"""

    id: UUID = Field(
        default_factory=uuid4,
        description="Stable identity of the timed message, shared by every translation of it. Stored with the message once sent, so a resumed interview does not send it again.",
    )
    message: str = Field(description="The message to display")

    time: int = Field(
        description="The time in seconds to wait before displaying the message"
    )
    include_in_history: bool = Field(
        False,
        description="Should the message be included in the interview history?",
    )
    as_modal: bool = Field(
        False,
        description="Should the message be shown as a modal? Defaults to False meaning it will be shown as a normal message.",
    )


class InterviewMessage(BaseModel):
    message: str


class InterviewGuideTemplate(InterviewGuideBase[QuestionBase]):
    model_config = {"title": "InterviewGuideTemplate"}


class InterviewGuide(InterviewGuideBase[Question]):
    model_config = {"title": "InterviewGuide"}

    timed_messages: list[TimedMessage] | None = Field(
        None,
        description="Messages that are displayed to the interviewee after a certain amount of time",
    )
    ai_generated_sections: int = 0

    def __init__(self, **data):
        super().__init__(**data)

        self.index_questions()

    def ids_at(
        self, section: int | None, main_question: int | None
    ) -> tuple[UUID | None, UUID | None]:
        """The ids of the section and question at a place in this guide, None
        where there is none.

        A place is only a position in this copy of the guide, which shuffling
        reorders and a new version moves; the ids are what the place means in
        every copy, and an interview stores them beside it.
        """
        if section is None or not 0 <= section < len(self.question_sections):
            return None, None
        here = self.question_sections[section]
        if main_question is None or not 0 <= main_question < len(here.questions):
            return here.id, None
        return here.id, here.questions[main_question].id

    def prompt_json(self) -> str:
        """The guide as JSON for an LLM prompt: its framing, introduction, outro
        and sections, each section as `QuestionSection.prompt_json` shows it."""
        return self.model_dump_json(
            include={
                "framing": True,
                "introduction": True,
                "outro": True,
                "question_sections": {"__all__": SECTION_PROMPT_FIELDS},
            },
            exclude_none=True,
        )

    @model_validator(mode="after")
    def _validate_ids(self):
        section_ids = [section.id for section in self.question_sections]
        question_ids = [
            question.id
            for section in self.question_sections
            for question in section.questions
        ]
        timed_ids = [message.id for message in self.timed_messages or []]
        for kind, ids in (
            ("section", section_ids),
            ("question", question_ids),
            ("timed message", timed_ids),
        ):
            if duplicates := sorted({str(i) for i in ids if ids.count(i) > 1}):
                raise ValueError(f"Duplicate {kind} id(s): {duplicates}")
        return self

    @model_validator(mode="after")
    def _validate_question_refs(self):
        self.sync_question_refs()
        return self

    def sync_question_refs(self):
        """Point every condition and reference at its question's current
        position.

        The id is the source of truth and the position is derived from it, so
        this must run whenever the guide is reordered (see `shuffle`): the
        interview loop reads answers back by position.
        """
        positions = {
            question.id: (n_section, n_question)
            for n_section, section in enumerate(self.question_sections)
            for n_question, question in enumerate(section.questions)
        }

        def resolve(question_id: UUID, label: str) -> QuestionIndex:
            if question_id not in positions:
                raise ValueError(f"{label} refers to a question that does not exist")
            return positions[question_id]

        for n_section, section in enumerate(self.question_sections):
            for n_question, question in enumerate(section.questions):
                label = f"question_sections[{n_section}].questions[{n_question}]"
                for block in (
                    block
                    for condition in question.conditions
                    for block in condition.blocks
                ):
                    ctx = block.question_context
                    ctx.question_index = resolve(ctx.question_id, f"{label} condition")

                for reference in question.references or []:
                    reference.question_index = resolve(
                        reference.question_id, f"{label} reference"
                    )

    @property
    def n_total_questions(self) -> int:
        return (
            sum(
                len(section.questions) + section.ai_generated_questions.n
                for section in self.question_sections
            )
            + self.ai_generated_sections * 5
        )

    def index_questions(self):
        for n_section, section in enumerate(self.question_sections):
            for n_question, question in enumerate(section.questions):
                # Avoids settings when shuffling
                if question.index is None:
                    indexes = [
                        question.index
                        for section in self.question_sections
                        for question in section.questions
                        if question.index
                    ]
                    if (index := (n_section, n_question)) in indexes:
                        warnings.warn(f"Index {index} already exists, overwriting")

                    question.index = index

    def condition_dependencies(self) -> list[tuple[UUID, UUID]]:
        """Pairs `(read, gated)` of question ids: the question a condition
        reads its answer from, and the question the condition hangs off.

        `read` has to be asked before `gated`, or there is no answer to read. A
        condition reading the question it hangs off is checked after that
        question is answered, so it constrains nothing and is left out.
        """
        return [
            (read, question.id)
            for section in self.question_sections
            for question in section.questions
            for condition in question.conditions
            for block in condition.blocks
            if (read := block.question_context.question_id) != question.id
        ]

    def condition_order_errors(self) -> list[GuideError]:
        """Conditions that read a question placed after the one they gate.

        Such a condition can never be evaluated -- the answer it reads does not
        exist yet -- and its absence is what lets `shuffle` fall back to the
        authored order. Checked when a guide is saved rather than on
        validation, so interview copies shuffled before the constraint existed
        still load.

        Each error is in the gated question's conditions, and names questions
        as the editor numbers them, "Question 5.2" counting from 1.
        """
        positions = {
            question.id: (n_section + 1, n_question + 1)
            for n_section, section in enumerate(self.question_sections)
            for n_question, question in enumerate(section.questions)
        }
        errors = []
        for read, gated in self.condition_dependencies():
            read_at, gated_at = positions[read], positions[gated]
            if read_at <= gated_at:
                continue
            read_no = ".".join(map(str, read_at))
            gated_no = ".".join(map(str, gated_at))
            errors.append(
                GuideError(
                    message=f"Question {gated_no} has a condition on question "
                    f"{read_no}, which is asked after it.",
                    fix=f"Move question {read_no} above question {gated_no}, "
                    "or change the condition.",
                    question_id=gated,
                    field="conditions",
                )
            )
        return errors

    def shuffle(self):
        """Shuffles sections and questions in the interview guide, based on
        their configuration, keeping every question a condition reads before
        the question the condition gates (see `shuffle_items`), and draws the
        order of each choice item's options, and each grid's rows, that asks
        for one."""
        section_of = {
            question.id: n_section
            for n_section, section in enumerate(self.question_sections)
            for question in section.questions
        }
        dependencies = self.condition_dependencies()

        self.question_sections = shuffle_items(
            self.question_sections,
            must_precede={
                (section_of[read], section_of[gated])
                for read, gated in dependencies
                if section_of[read] != section_of[gated]
            },
        )

        for section in self.question_sections:
            position = {question.id: n for n, question in enumerate(section.questions)}
            section.questions = shuffle_items(
                section.questions,
                must_precede={
                    (position[read], position[gated])
                    for read, gated in dependencies
                    if read in position and gated in position
                },
            )

        for section in self.question_sections:
            for question in section.questions:
                if question.survey_item is not None:
                    question.survey_item.draw_order()

        self.index_questions()
        self.sync_question_refs()

    def reduce(self):
        """Reduce the interview guide to contain one probe per main question.
        Used as a utility when synthesizing fixed answers.
        """

        for section in self.question_sections:
            for question in section.questions:
                if question.can_answer:
                    question.max_probes_n = 1
                    question.max_probes_time = None
