"""Problems in a guide, told to whoever edits it.

Each names where it is, so an editor can be taken there: the question or
section by id, and the field under it the problem is in.
"""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, ValidationError


class GuideError(BaseModel):
    """A problem that keeps a guide from being valid."""

    message: str = Field(description="What is wrong, in a sentence.")
    fix: str | None = Field(None, description="How to fix it, if not obvious.")
    question_id: UUID | None = Field(
        None, description="The question it is in, if it is in one."
    )
    section_id: UUID | None = Field(
        None, description="The section it is in, if it is in one."
    )
    field: str | None = Field(
        None,
        description="The field of the question (or section) it is in, e.g. "
        "`conditions`, if it is in one.",
    )


def _at(data: Any, *path: str | int) -> Any:
    for key in path:
        try:
            data = data[key]
        except (KeyError, IndexError, TypeError):
            return None
    return data


def _id(value: Any) -> UUID | None:
    try:
        return UUID(str(value))
    except ValueError:
        return None


_LABELLED = {"conditions": "Condition", "blocks": "Block"}


def _place(path: list[str | int]) -> str:
    """`path`, below a question, as the editor labels it: conditions and blocks
    counted from 1 ("Condition 1, Block 2"), anything else as it is."""
    parts: list[str] = []
    i = 0
    while i < len(path):
        label = _LABELLED.get(str(path[i]))
        index = path[i + 1] if i + 1 < len(path) else None
        if label and isinstance(index, int):
            parts.append(f"{label} {index + 1}")
            i += 2
        elif label or isinstance(path[i], int):
            i += 1
        elif path[i] == "evaluation":
            i += 2 if i + 1 < len(path) and isinstance(path[i + 1], int) else 1
        else:
            parts.append(str(path[i]))
            i += 1
    return ", ".join(parts)


def validation_errors(error: ValidationError, data: Any) -> list[GuideError]:
    """`error`, raised validating the guide `data`, as one `GuideError` per
    problem, named by the question or section it is in ("Question 5.2"), as
    the editor numbers them."""
    errors = []
    for e in error.errors():
        loc, message = e["loc"], e["msg"].removeprefix("Value error, ")
        if place := e.get("ctx", {}).get("place"):
            # Already names its question; only the field is left to say.
            s, q = place
            question = _at(data, "question_sections", s, "questions", q)
            errors.append(
                GuideError(
                    message=message,
                    question_id=_id(_at(question, "id")),
                    field="conditions",
                )
            )
            continue
        match loc:
            case ("question_sections", int(s), "questions", int(q), *rest):
                question = _at(data, "question_sections", s, "questions", q)
                where, section_id = f"Question {s + 1}.{q + 1}", None
                question_id = _id(_at(question, "id"))
            case ("question_sections", int(s), *rest):
                where, question_id = f"Section {s + 1}", None
                section_id = _id(_at(data, "question_sections", s, "id"))
            case _:
                where, question_id, section_id, rest = None, None, None, list(loc)
        field = str(rest[0]) if rest else None
        path = _place(rest)
        name = ", ".join(filter(None, [where, path]))
        errors.append(
            GuideError(
                message=f"{name}: {message}" if name else message,
                question_id=question_id,
                section_id=section_id,
                field=field,
            )
        )
    return errors
