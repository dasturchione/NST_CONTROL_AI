"""Response schemas for the vision API."""

from enum import Enum

from pydantic import BaseModel
from pydantic import Field


class ImageInspectResult(BaseModel):
    """Geometric metadata returned for an inspected image."""

    filename: str
    width: int
    height: int
    channels: int


class RejectionReason(str, Enum):
    """Why the pipeline accepted or rejected an image.

    ``OK`` means a confident, validated reading was produced. Every other
    value means the result was rejected rather than guessed.
    """

    OK = "ok"
    NO_METER = "no_meter"  # no meter detected in the image
    LOW_QUALITY = "low_quality"  # image too blurry / unusable
    UNREADABLE = "unreadable"  # meter present but digits not readable
    LOW_CONFIDENCE = "low_confidence"  # reading found but below threshold


class MeterReadingResult(BaseModel):
    """Final meter reading result returned to the backend.

    A reading is returned **only** when ``status == ok``. In every other case
    ``reading`` is ``None`` and ``status`` explains why it was rejected, so the
    caller never receives an approximate / guessed value.
    """

    meter_found: bool = Field(alias="meterFound")
    reading: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    status: RejectionReason = RejectionReason.OK

    model_config = {"populate_by_name": True, "use_enum_values": True}
