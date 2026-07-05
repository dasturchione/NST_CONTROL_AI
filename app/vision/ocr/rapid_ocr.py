"""RapidOCR-based recognition of meter readings.

RapidOCR runs the PP-OCR (PaddleOCR) models on onnxruntime, so it needs no
``paddlepaddle`` and installs cleanly on newer Python versions. ``rapidocr``
is imported lazily so the service can still run with the stub engine when the
package is not installed. The model is initialised once at startup.
"""

import numpy as np
from loguru import logger

from app.vision.ocr.base import OcrEngine
from app.vision.ocr.base import OcrResult


class RapidOcrEngine(OcrEngine):
    """Recognises digits from a meter crop using RapidOCR (onnxruntime)."""

    def __init__(self) -> None:
        """Initialise the RapidOCR model.

        Raises:
            RuntimeError: If ``rapidocr-onnxruntime`` is not installed.
        """

        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "rapidocr-onnxruntime is required for OCR_BACKEND=rapid. "
                "Install it via requirements-ml.txt."
            ) from exc

        self._ocr = RapidOCR()
        logger.info("Initialised RapidOCR engine")

    def read(self, image: np.ndarray) -> OcrResult:
        """Recognise the meter text and aggregate a confidence score.

        RapidOCR returns ``(results, elapsed)`` where ``results`` is a list of
        ``[box, text, confidence]`` entries (or ``None`` when nothing is found).
        """

        results, _ = self._ocr(image)
        lines = self._extract(results)

        if not lines:
            logger.debug("RapidOCR found no text")
            return OcrResult(text="", confidence=0.0)

        text = "".join(segment for segment, _ in lines)
        confidence = sum(conf for _, conf in lines) / len(lines)
        return OcrResult(text=text, confidence=float(confidence))

    @staticmethod
    def _extract(results) -> list[tuple[str, float]]:
        """Extract ``(text, confidence)`` pairs from RapidOCR output."""

        if not results:
            return []

        pairs: list[tuple[str, float]] = []
        for entry in results:
            try:
                _, text, confidence = entry
                pairs.append((str(text), float(confidence)))
            except (ValueError, TypeError):
                continue
        return pairs
