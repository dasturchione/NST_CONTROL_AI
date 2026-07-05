"""Placeholder OCR engine used until PaddleOCR is integrated (Bosqich 3)."""

import numpy as np
from loguru import logger

from app.vision.ocr.base import OcrEngine
from app.vision.ocr.base import OcrResult


class StubOcrEngine(OcrEngine):
    """Returns an empty, zero-confidence result.

    Allows the full pipeline and API contract to be exercised before a real
    OCR backend is wired in. Replaced by :class:`PaddleOcrEngine` in Bosqich 3.
    """

    def read(self, image: np.ndarray) -> OcrResult:
        logger.debug("StubOcrEngine invoked on image shape {}", image.shape)
        return OcrResult(text="", confidence=0.0)
