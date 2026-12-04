from enum import StrEnum
from typing import Literal

from pydantic import BaseModel


class ConditionTrigger(StrEnum):
    MATCH = "match"
    CLASSIFICATION = "classification"


class ConditionAction(StrEnum):
    END_INTERVIEW = "end_interview"
    SKIP_SECTION = "skip_section"
    SKIP_QUESTION = "skip_question"
    SKIP_PROBES = "skip_probes"


class ConditionEnding(StrEnum):
    """What the respondent is shown last when an end-interview condition ends
    the interview."""

    # The guide's outro, as at the end of any interview.
    OUTRO = "outro"
    # Nothing: the interview stops.
    NONE = "none"
    # The condition's own `end_message`, e.g. for someone screened out, whom
    # the outro's thanks for taking part would not fit.
    MESSAGE = "message"


# A security assessment only happens once an answer has been given, so the
# question can no longer be skipped -- skipping its remaining probes is the same
# thing.
type SecurityAction = Literal[
    ConditionAction.SKIP_PROBES,
    ConditionAction.SKIP_SECTION,
    ConditionAction.END_INTERVIEW,
]


class ProbingContext(StrEnum):
    SECTION = "section"
    QUESTION = "question"


class ProbeSteering(StrEnum):
    """How closely the probes follow a question's suggested probes.

    - loose: the model may use a suggestion, paraphrased, or ask its own.
    - reword: every probe is one of the suggestions, reworded to fit the
      conversation -- it may build on the respondent's last answer.
    - strict: every probe is one of the suggestions, asked as written.

    Under reword and strict, probing ends once no suggestion is left to ask.
    """

    LOOSE = "loose"
    REWORD = "reword"
    STRICT = "strict"

    @property
    def must_use_suggestion(self) -> bool:
        return self in (ProbeSteering.REWORD, ProbeSteering.STRICT)


class SecurityIntervention(BaseModel):
    """Marks a message as sent by the security check, to be shown in a modal
    rather than in the chat."""

    # Which decision triggered is deliberately left out, as it is sent to the
    # respondent's client.
    action: SecurityAction
    respondent_override: bool


class SecurityOverride(StrEnum):
    """The respondent's answer to a security intervention with
    `respondent_override`, sent back as the content of an ordinary message."""

    ACCEPT = "accept"
    """Let the intervention's action go ahead."""
    OVERRIDE = "override"
    """Carry on with the interview as if nothing had triggered."""
