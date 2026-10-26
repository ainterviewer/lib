from pathlib import Path
from typing import Literal, Protocol, Self
from uuid import UUID

from pydantic import UUID4, BaseModel, Field, model_validator

from ainterviewer.embedding import EmbeddingChunk
from ainterviewer.events import InputEvent, InputRequested, OutboundEvent
from ainterviewer.interview_guides import InterviewGuide
from ainterviewer.interview_guides.media import Audio, Image, Video
from ainterviewer.interview_guides.survey_items import SurveyItem
from ainterviewer.interview_guides.types import SecurityIntervention
from ainterviewer.types import (
    Feedback,
    InterviewEndReason,
    InterviewStatus,
    MessageRole,
    MessageType,
)


class ReceivedData(BaseModel):
    type: Literal["message", "image", "audio"]
    message_type: MessageType | None = None
    content: str
    filename: str | None = Field(None, description="filename for media asset")

    @model_validator(mode="after")
    def validate_model(self) -> Self:
        if self.filename is not None and self.type == "message":
            raise ValueError(
                "Cannot specify filename for messages with `type == 'message'`"
            )
        return self


class _OutgoingData(BaseModel):
    content: str
    role: MessageRole
    message_id: int
    feedback: Feedback | None = None
    image: Image | list[Image] | None = None
    survey_item: SurveyItem | None = None
    security_intervention: SecurityIntervention | None = None

    def model_dump(self, **kwargs):
        # NOTE:
        # Set 'json' mode as default if not explicitly overridden
        if "mode" not in kwargs:
            kwargs["mode"] = "json"
        return super().model_dump(**kwargs)


class OutgoingHistoryMessage(_OutgoingData):
    type: Literal["history"] = "history"


class OutgoingMessage(_OutgoingData):
    type: Literal["message"] = "message"
    can_answer: bool = True
    # Whether the respondent may skip this question (the guide's `can_skip`).
    # A skip sent for one that cannot be is ignored.
    can_skip: bool = True
    user_image: bool = False
    progress: float | None = Field(default=None, ge=0, le=100)
    is_probe: bool = False
    # The guide question this asks, as its main question or one of its
    # probes; None for anything else (introduction, outro, timed messages).
    # Lets a client tell which question it is answering without counting
    # messages, which shuffling and conditions make unreliable.
    question_id: UUID | None = None
    # A timed message the guide asks to be shown in a modal rather than in
    # the chat.
    as_modal: bool = False


class OutgoingData(BaseModel):
    type: Literal["data"] = "data"
    content: str | None = None
    progress: float | None = Field(default=None, ge=0, le=100)
    error: Literal["InstanceInitializing", "InferenceError"] | None = None

    def model_dump(self, **kwargs):
        # NOTE:
        # Sets 'json' mode as default if not explicitly overridden
        if "mode" not in kwargs:
            kwargs["mode"] = "json"

        return super().model_dump(**kwargs)


class IOProtocol(Protocol):
    async def send_data(self, data: OutgoingData | OutgoingMessage) -> None: ...

    async def receive_message(
        self,
        message_id: int,
        message_type: MessageType | None = None,
    ) -> tuple[str, MessageType, str | None]:
        """Returns the message text, its type, and the filename of the media
        asset backing it (e.g. the audio recording a transcript came from),
        if any."""
        ...


class StoredMessage(Protocol):
    """A message as stored by the `PersistenceProtocol` and handed back to
    resume an interview. The stored row's own class lives with whoever stores
    it, not in this library.

    Only the fields `AInterviewer` reads off it so far; the rest of the
    resume path still takes the rows untyped.
    """

    content: str
    role: MessageRole
    section: int | None
    main_question: int | None
    can_answer: bool
    skipped_by_condition: bool
    # The guide's `TimedMessage.id` on a timed message, None on any other.
    timed_message_id: UUID | None
    # On a probe asked from one of the question's suggested probes, under
    # reword or strict steering: that suggestion. None on any other message.
    suggested_probe: str | None


class PersistenceProtocol(Protocol):
    def update_interview_status(
        self,
        project_id: UUID4,
        interview_id: UUID4,
        status: InterviewStatus,
        time_spent: int = 0,
        end_reason: InterviewEndReason | None = None,
    ):
        """Record the interview's status. `end_reason` is given only with
        `InterviewStatus.COMPLETED`."""
        ...

    def update_interview_guide(
        self,
        project_id: UUID4,
        interview_id: UUID4,
        interview_guide: InterviewGuide,
    ): ...

    def insert_message(
        self,
        message_id: int,
        content: str,
        role: MessageRole,
        interview_id: UUID4,
        project_id: UUID4,
        message_type: MessageType = MessageType.TEXT,
        can_answer: bool = True,
        include_in_history: bool = True,
        attachment: Path | None = None,
        audio_file: str | None = None,
        survey_item: SurveyItem | None = None,
        image: Image | list[Image] | None = None,
        section: int | None = None,
        main_question: int | None = None,
        sub_question: int | None = None,
        is_introduction: bool = False,
        outro: bool = False,
        # Set on a timed message only: the guide's `TimedMessage.id`.
        timed_message_id: UUID | None = None,
        skipped_by_condition: bool = False,
        security_intervention: SecurityIntervention | None = None,
        # On a probe asked from one of the question's suggested probes: that
        # suggestion, with its variables filled in.
        suggested_probe: str | None = None,
        # The ids of the guide section and question `section` / `main_question`
        # are a place of, in this interview's guide. The place is only a
        # position in this interview's copy, which shuffling reorders and a new
        # version of the guide moves; the ids are the same for every interview.
        # A probe and its answer carry their main question's id.
        section_id: UUID | None = None,
        question_id: UUID | None = None,
    ) -> int: ...

    def insert_task(
        self,
        message_id: int,
        interview_id: UUID4,
        project_id: UUID4,
        task: str,
        reason: str | None = None,
        context: str | None = None,
        content: str | None = None,
        response: str | None = None,
        model: str | None = None,
        time_spend: int | None = None,
    ): ...

    async def save_media(self, image: Image | Audio | Video): ...


class EmbeddingProtocol(Protocol):
    """Sink for embeddable chunks produced during an interview.

    Implementations must be cheap and must not raise: `AInterviewer` calls this
    on the interview's critical path, and an interview must never fail because
    an embedding backend is unreachable. Queue the chunk and return.
    """

    async def embed_chunk(self, chunk: EmbeddingChunk) -> None: ...


class EngineHost(Protocol):
    """Everything `AInterviewer` needs from whatever runs it."""

    async def emit(self, event: OutboundEvent) -> None:
        """Takes one output event. May be called concurrently -- background
        work such as the security check emits while the interview runs -- so an
        implementation writing to a single stream must serialise. Events from
        one caller arrive in the order it emitted them."""
        ...

    async def next_input(self, request: InputRequested) -> InputEvent:
        """Puts `request` to the respondent and waits for the answer. The host
        delivers the request itself; the engine does not emit it as well."""
        ...
