from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ainterviewer.agents.types import ProbingStrategy


class InterviewConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)

    with_consent: bool = Field(
        True,
        description="Whether to ask for consent before starting the interview",
    )
    with_welcome: bool = Field(
        True,
        description="Whether to show a welcome message before starting the interview",
    )
    with_audio: bool = Field(
        False,
        description="Allows the respondents to record their answers as audio messages which are transcribed before send as answers to the AInterviewer.",
    )
    block_paste: bool = Field(
        False,
        description="Stops respondents from pasting or dropping text into their answers, and turns off the browser's autocomplete there.",
    )

    probing_strategy: set[ProbingStrategy] = Field(
        default_factory=lambda: {ProbingStrategy.STANDARD}
    )
