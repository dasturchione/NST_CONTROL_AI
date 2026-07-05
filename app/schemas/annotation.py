"""Schemas for the developer annotation UI."""

from enum import Enum

from pydantic import BaseModel
from pydantic import Field


class DatasetSplit(str, Enum):
    """Which dataset split a labelled sample belongs to."""

    TRAIN = "train"
    VAL = "val"


class YoloBox(BaseModel):
    """A single YOLO-format bounding box (normalised to [0, 1])."""

    cls: int = Field(ge=0, default=0)
    xc: float = Field(ge=0.0, le=1.0)
    yc: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)

    def to_line(self) -> str:
        """Render as a single YOLO label line."""

        return f"{self.cls} {self.xc:.6f} {self.yc:.6f} {self.w:.6f} {self.h:.6f}"


class UploadResponse(BaseModel):
    """Returned after staging an uploaded image."""

    image_id: str
    filename: str
    width: int
    height: int


class SaveRequest(BaseModel):
    """Request to persist a labelled sample into the dataset."""

    image_id: str
    name: str = Field(min_length=1, max_length=100)
    split: DatasetSplit = DatasetSplit.TRAIN
    boxes: list[YoloBox] = Field(min_length=1)


class SaveResponse(BaseModel):
    """Result of saving a labelled sample."""

    image_path: str
    label_path: str
    boxes: int


class SampleInfo(BaseModel):
    """A labelled sample listed in the dataset view."""

    name: str
    split: DatasetSplit
    image_url: str  # relative to the dashboard base, e.g. image/train/x.jpg
    boxes: list[YoloBox]


class SamplesResponse(BaseModel):
    """Dataset listing with per-split counts."""

    counts: dict[str, int]
    samples: list[SampleInfo]


class TrainRequest(BaseModel):
    """Parameters for a training run."""

    model: str = "yolov8n.pt"
    epochs: int = Field(default=100, ge=1, le=1000)
    imgsz: int = Field(default=640, ge=64, le=2048)
    batch: int = Field(default=16, ge=1, le=128)
    device: str = "cpu"


class TrainStatus(BaseModel):
    """Current state of the training subprocess."""

    state: str  # idle | running | finished | failed
    returncode: int | None = None
    started_at: str | None = None
    weights_ready: bool = False
    log: list[str] = Field(default_factory=list)
