"""PaddleOCR-based recognition of meter readings (Bosqich 3).

``paddleocr`` is imported lazily so the service can run with the stub engine
without it installed. The model is initialised once at startup and reused.
"""

import numpy as np
from loguru import logger

from app.vision.ocr.base import OcrEngine
from app.vision.ocr.base import OcrResult


class PaddleOcrEngine(OcrEngine):
    """Recognises digits from a meter crop using PaddleOCR."""

    def __init__(self, lang: str = "en", use_gpu: bool = False) -> None:
        """Initialise the PaddleOCR model.

        Args:
            lang: Recognition language model to load.
            use_gpu: Whether to run inference on GPU.

        Raises:
            RuntimeError: If ``paddleocr`` is not installed.
        """

        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "paddleocr is required for OCR_BACKEND=paddle. "
                "Install it via requirements-ml.txt."
            ) from exc

        self._ocr = PaddleOCR(lang=lang, use_angle_cls=True, use_gpu=use_gpu, show_log=False)
        logger.info("Initialised PaddleOCR (lang={}, gpu={})", lang, use_gpu)

    def read(self, image: np.ndarray) -> OcrResult:
        """Recognise the meter text and aggregate a confidence score.

        Concatenates every recognised text line (top-to-bottom order as
        returned by PaddleOCR) and averages the per-line confidences.
        """

        raw = self._ocr.ocr(image, cls=True)
        lines = self._flatten(raw)

        if not lines:
            logger.debug("PaddleOCR found no text")
            return OcrResult(text="", confidence=0.0)

        text = "".join(segment for segment, _ in lines)
        confidence = sum(conf for _, conf in lines) / len(lines)
        return OcrResult(text=text, confidence=float(confidence))

    @staticmethod
    def _flatten(raw) -> list[tuple[str, float]]:
        """Extract ``(text, confidence)`` pairs from PaddleOCR output.

        Tolerates the different result shapes returned across PaddleOCR
        versions (``None``, nested per-image lists).
        """

        if not raw:
            return []

        pairs: list[tuple[str, float]] = []
        for page in raw:
            if not page:
                continue
            for line in page:
                # line == [box, (text, confidence)]
                try:
                    text, confidence = line[1]
                    pairs.append((str(text), float(confidence)))
                except (IndexError, TypeError, ValueError):
                    continue
        return pairs
