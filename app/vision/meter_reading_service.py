"""End-to-end water-meter reading pipeline orchestration.

Pipeline with rejection gates:
    load -> quality -> detect -> crop -> preprocess -> OCR -> validate -> confidence

A reading is returned only when every gate passes. Otherwise the result is
rejected (``reading=None``) with a ``status`` explaining why, so the caller
never receives an approximate value.
"""

from pathlib import Path

import numpy as np
from loguru import logger

from app.schemas.vision import MeterReadingResult
from app.schemas.vision import RejectionReason
from app.vision.detection.base import BoundingBox
from app.vision.detection.base import MeterDetector
from app.vision.image.image_loader import ImageLoader
from app.vision.ocr.base import OcrEngine
from app.vision.preprocessing.base import PreprocessingPipeline
from app.vision.quality.image_quality import ImageQualityChecker
from app.vision.validation.reading_validator import ReadingValidator


class MeterReadingService:
    """Coordinates the full pipeline that turns an image into a reading."""

    def __init__(
        self,
        loader: ImageLoader,
        quality: ImageQualityChecker,
        detector: MeterDetector,
        preprocessing: PreprocessingPipeline,
        ocr: OcrEngine,
        validator: ReadingValidator,
        confidence_threshold: float,
        ocr_min_confidence: float,
    ) -> None:
        self._loader = loader
        self._quality = quality
        self._detector = detector
        self._preprocessing = preprocessing
        self._ocr = ocr
        self._validator = validator
        self._confidence_threshold = confidence_threshold
        self._ocr_min_confidence = ocr_min_confidence

    def read(self, image_path: Path) -> MeterReadingResult:
        """Run the pipeline on a stored image, rejecting uncertain results.

        Args:
            image_path: Path to the uploaded image.

        Returns:
            A :class:`MeterReadingResult`. ``reading`` is set only on ``ok``.

        Raises:
            InvalidImageError: If the image cannot be loaded.
        """

        image = self._loader.load(image_path)
        name = image_path.name

        # Gate A — image quality.
        if not self._quality.check(image).is_acceptable:
            return self._reject(RejectionReason.LOW_QUALITY, name, meter_found=False)

        # Gate B — detection.
        detection = self._detector.detect(image)
        if detection is None:
            return self._reject(RejectionReason.NO_METER, name, meter_found=False)

        # ``meter_found`` on failure depends on whether the detector really
        # asserts a meter is present (YOLO) or just returns the whole frame.
        found_on_reject = self._detector.asserts_presence

        crop = self._crop(image, detection.box)
        preprocessed = self._preprocessing.run(crop)
        ocr_result = self._ocr.read(preprocessed)

        # Gate C — OCR confidence.
        if ocr_result.confidence < self._ocr_min_confidence:
            logger.info("Low OCR confidence {:.2f} in {}", ocr_result.confidence, name)
            return self._reject(RejectionReason.UNREADABLE, name, meter_found=found_on_reject)

        # Gate D — reading validation.
        validated = self._validator.validate(ocr_result.text)
        if not validated.is_valid:
            return self._reject(RejectionReason.UNREADABLE, name, meter_found=found_on_reject)

        # Gate E — final confidence.
        confidence = self._combine_confidence(detection.confidence, ocr_result.confidence)
        if confidence < self._confidence_threshold:
            logger.info("Reading {} below threshold ({:.2f}) in {}", validated.reading, confidence, name)
            return MeterReadingResult(
                meter_found=found_on_reject,
                reading=None,
                confidence=confidence,
                status=RejectionReason.LOW_CONFIDENCE,
            )

        logger.info("Read {} from {} (confidence={})", validated.reading, name, confidence)
        return MeterReadingResult(
            meter_found=True,
            reading=validated.reading,
            confidence=confidence,
            status=RejectionReason.OK,
        )

    # --- helpers --------------------------------------------------------

    @staticmethod
    def _reject(reason: RejectionReason, name: str, meter_found: bool) -> MeterReadingResult:
        logger.info("Rejected {}: {}", name, reason.value)
        return MeterReadingResult(
            meter_found=meter_found, reading=None, confidence=0.0, status=reason
        )

    @staticmethod
    def _crop(image: np.ndarray, box: BoundingBox) -> np.ndarray:
        """Crop ``image`` to ``box``, clamped to the image bounds."""

        height, width = image.shape[:2]
        x1 = max(0, min(box.x1, width))
        y1 = max(0, min(box.y1, height))
        x2 = max(x1, min(box.x2, width))
        y2 = max(y1, min(box.y2, height))
        return image[y1:y2, x1:x2]

    @staticmethod
    def _combine_confidence(detection_conf: float, ocr_conf: float) -> float:
        """Combine detection and OCR confidence into a single score.

        Uses the product so that low confidence at either stage lowers the
        overall score.
        """

        return round(max(0.0, min(1.0, detection_conf * ocr_conf)), 4)
