"""Developer-only dashboard: annotation, dataset management and training.

This router is mounted only when ``settings.DEV_MODE`` is true (see
``create_app``), so it does not exist at all in production.
"""

from pathlib import Path

from fastapi import APIRouter
from fastapi import Depends
from fastapi import File
from fastapi import UploadFile
from fastapi.responses import HTMLResponse
from fastapi.responses import Response

from app.schemas.annotation import DatasetSplit
from app.schemas.annotation import SamplesResponse
from app.schemas.annotation import SaveRequest
from app.schemas.annotation import SaveResponse
from app.schemas.annotation import TrainRequest
from app.schemas.annotation import TrainStatus
from app.schemas.annotation import UploadResponse
from app.services.dataset_service import DatasetService
from app.services.training_service import TrainingService
from app.services.training_service import get_training_service

router = APIRouter(prefix="/dev", tags=["Dev dashboard"])

_TEMPLATE = Path(__file__).resolve().parent.parent.parent / "web" / "dashboard.html"

_MEDIA_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def get_dataset_service() -> DatasetService:
    """Provide a :class:`DatasetService` instance."""

    return DatasetService()


def get_trainer() -> TrainingService:
    """Provide the training service singleton."""

    return get_training_service()


@router.get("", response_class=HTMLResponse, include_in_schema=False)
def dashboard_page() -> HTMLResponse:
    """Serve the single-page dev dashboard."""

    return HTMLResponse(_TEMPLATE.read_text(encoding="utf-8"))


# --- Annotation -------------------------------------------------------

@router.post("/upload", response_model=UploadResponse)
async def upload_image(
    image: UploadFile = File(...),
    service: DatasetService = Depends(get_dataset_service),
) -> UploadResponse:
    """Stage an uploaded image and return its id and dimensions."""

    content = await image.read()
    return service.stage_upload(image.filename or "image.jpg", content)


@router.post("/save", response_model=SaveResponse)
def save_sample(
    request: SaveRequest,
    service: DatasetService = Depends(get_dataset_service),
) -> SaveResponse:
    """Persist a labelled sample into the dataset."""

    image_path, label_path = service.save_sample(request)
    return SaveResponse(
        image_path=str(image_path),
        label_path=str(label_path),
        boxes=len(request.boxes),
    )


# --- Dataset ----------------------------------------------------------

@router.get("/samples", response_model=SamplesResponse)
def list_samples(
    service: DatasetService = Depends(get_dataset_service),
) -> SamplesResponse:
    """Return all labelled samples with boxes and per-split counts."""

    return SamplesResponse(
        counts=service.count_samples(),
        samples=service.list_samples(),
    )


@router.get("/image/{split}/{filename}", include_in_schema=False)
def get_image(
    split: DatasetSplit,
    filename: str,
    service: DatasetService = Depends(get_dataset_service),
) -> Response:
    """Serve a dataset image (for previews)."""

    path = service.get_image_path(split, filename)
    media = _MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    return Response(content=path.read_bytes(), media_type=media)


@router.delete("/sample/{split}/{name}")
def delete_sample(
    split: DatasetSplit,
    name: str,
    service: DatasetService = Depends(get_dataset_service),
) -> dict[str, bool]:
    """Delete a sample's image and label."""

    service.delete_sample(split, name)
    return {"deleted": True}


# --- Training ---------------------------------------------------------

@router.post("/train", response_model=TrainStatus)
def start_training(
    request: TrainRequest,
    trainer: TrainingService = Depends(get_trainer),
) -> TrainStatus:
    """Start a YOLO training run in the background."""

    return trainer.start(request)


@router.get("/train", response_model=TrainStatus)
def training_status(
    trainer: TrainingService = Depends(get_trainer),
) -> TrainStatus:
    """Return the current training status and log."""

    return trainer.status()


@router.delete("/train", response_model=TrainStatus)
def stop_training(
    trainer: TrainingService = Depends(get_trainer),
) -> TrainStatus:
    """Stop the current training run."""

    return trainer.stop()
