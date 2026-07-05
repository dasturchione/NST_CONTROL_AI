"""Passthrough detector: treats the whole frame as the meter region.

Used when detection is disabled (``DETECTOR_BACKEND=passthrough``), i.e. the
OCR-only mode where the user frames the meter manually. Confidence is neutral
(1.0) so that the final score is driven entirely by the OCR stage.
"""

import numpy as np
from loguru import logger

from app.vision.detection.base import BoundingBox
from app.vision.detection.base import Detection
from app.vision.detection.base import MeterDetector


class PassthroughMeterDetector(MeterDetector):
    """Returns the full image as the detected region with neutral confidence."""

    def detect(self, image: np.ndarray) -> Detection | None:
        height, width = image.shape[:2]
        logger.debug("Passthrough detector: full frame {}x{}", width, height)
        return Detection(
            box=BoundingBox(x1=0, y1=0, x2=width, y2=height),
            confidence=1.0,
        )
