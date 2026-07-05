from fastapi import APIRouter
from fastapi import Depends
from fastapi import File
from fastapi import Request
from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.v1.dependencies import get_meter_reading_service
from app.api.v1.dependencies import get_upload_service
from app.core.config import settings
from app.schemas.common import ApiResponse
from app.services.upload_service import UploadService
from app.vision.meter_reading_service import MeterReadingService

router = APIRouter(prefix="/vision", tags=["Vision"])


@router.post("/read-meter", response_model=ApiResponse)
async def read_meter(
    image: UploadFile = File(...),
    upload_service: UploadService = Depends(get_upload_service),
    meter_service: MeterReadingService = Depends(get_meter_reading_service),
) -> ApiResponse:
    """Accept a water-meter image and return the recognised reading.

    Runs the full detect -> crop -> preprocess -> OCR -> validate pipeline.
    The blocking CV/OCR work is offloaded to a thread so the event loop is
    not stalled.
    """

    path = await upload_service.save(image)
    result = await run_in_threadpool(meter_service.read, path)

    return ApiResponse(
        success=True,
        message="Meter image processed successfully.",
        data=result.model_dump(by_alias=True),
    )


@router.get("/health")
def health(request: Request) -> dict[str, object]:
    """Readiness probe reporting whether the AI model is loaded.

    ``model_ready`` is False when the weights are missing or a dependency
    failed to import; ``detail`` then explains why.
    """

    ready = getattr(request.app.state, "meter_reading_service", None) is not None
    return {
        "status": "ok",
        "model_ready": ready,
        "detector": settings.DETECTOR_BACKEND.value,
        "ocr": settings.OCR_BACKEND.value,
        "detail": None if ready else getattr(request.app.state, "model_error", None),
    }
