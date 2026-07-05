"""FastAPI dependency providers and pipeline assembly for the vision API.

Backend selection (which detector / OCR engine) is driven entirely by
:mod:`app.core.config`, so switching between the skeleton, OCR-only and full
pipelines is a configuration change — no code edits required.
"""

from fastapi import Request
from loguru import logger

from app.core.config import DetectorBackend
from app.core.config import OcrBackend
from app.core.config import settings
from app.core.exceptions import ModelUnavailableError
from app.services.upload_service import UploadService
from app.vision.detection.base import MeterDetector
from app.vision.detection.passthrough_detector import PassthroughMeterDetector
from app.vision.image.image_loader import ImageLoader
from app.vision.meter_reading_service import MeterReadingService
from app.vision.ocr.base import OcrEngine
from app.vision.ocr.stub_ocr import StubOcrEngine
from app.vision.preprocessing.base import PreprocessingPipeline
from app.vision.preprocessing.steps import Denoise
from app.vision.preprocessing.steps import ToGrayscale
from app.vision.quality.image_quality import ImageQualityChecker
from app.vision.validation.reading_validator import ReadingValidator


def _build_detector() -> MeterDetector:
    """Select and construct the detector from configuration."""

    backend = settings.DETECTOR_BACKEND
    if backend is DetectorBackend.PASSTHROUGH:
        return PassthroughMeterDetector()

    if backend is DetectorBackend.YOLO:
        # Imported lazily so ultralytics is only required when actually used.
        from app.vision.detection.yolo_detector import YoloMeterDetector

        return YoloMeterDetector(
            weights_path=settings.YOLO_WEIGHTS,
            conf_threshold=settings.YOLO_CONF_THRESHOLD,
            device=settings.YOLO_DEVICE,
        )

    raise ValueError(f"Unsupported detector backend: {backend}")


def _build_ocr() -> OcrEngine:
    """Select and construct the OCR engine from configuration."""

    backend = settings.OCR_BACKEND
    if backend is OcrBackend.STUB:
        return StubOcrEngine()

    if backend is OcrBackend.RAPID:
        from app.vision.ocr.rapid_ocr import RapidOcrEngine

        return RapidOcrEngine()

    if backend is OcrBackend.PADDLE:
        from app.vision.ocr.paddle_ocr import PaddleOcrEngine

        return PaddleOcrEngine(
            lang=settings.PADDLE_LANG,
            use_gpu=settings.PADDLE_USE_GPU,
        )

    raise ValueError(f"Unsupported OCR backend: {backend}")


def build_meter_reading_service() -> MeterReadingService:
    """Construct the meter-reading pipeline based on configuration.

    Called once at startup (see ``lifespan``). Heavy models are loaded here,
    not per request.
    """

    logger.info(
        "Building pipeline (detector={}, ocr={})",
        settings.DETECTOR_BACKEND.value,
        settings.OCR_BACKEND.value,
    )
    return MeterReadingService(
        loader=ImageLoader(),
        quality=ImageQualityChecker(blur_threshold=settings.BLUR_THRESHOLD),
        detector=_build_detector(),
        preprocessing=PreprocessingPipeline([ToGrayscale(), Denoise()]),
        ocr=_build_ocr(),
        validator=ReadingValidator(),
        confidence_threshold=settings.CONFIDENCE_THRESHOLD,
        ocr_min_confidence=settings.OCR_MIN_CONFIDENCE,
    )


def get_upload_service() -> UploadService:
    """Provide an :class:`UploadService` instance."""

    return UploadService()


def get_meter_reading_service(request: Request) -> MeterReadingService:
    """Return the pipeline built at startup, or raise if the model is missing.

    Raises:
        ModelUnavailableError: If the model failed to load at startup.
    """

    service = getattr(request.app.state, "meter_reading_service", None)
    if service is None:
        reason = getattr(request.app.state, "model_error", None)
        raise ModelUnavailableError(
            f"AI model is not available: {reason}" if reason else None
        )
    return service
