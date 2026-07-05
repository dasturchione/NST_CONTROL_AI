"""Image quality gating — rejects unusable (blurry) images up front."""

from dataclasses import dataclass

import cv2
import numpy as np
from loguru import logger


@dataclass(frozen=True)
class QualityResult:
    """Outcome of an image quality check."""

    is_acceptable: bool
    blur_score: float


class ImageQualityChecker:
    """Rejects images that are too blurry to read reliably.

    Sharpness is estimated with the variance of the Laplacian: sharp images
    have high-frequency edges (high variance), blurry ones do not. This is a
    cheap, well-established heuristic.
    """

    def __init__(self, blur_threshold: float) -> None:
        self._blur_threshold = blur_threshold

    def check(self, image: np.ndarray) -> QualityResult:
        """Assess whether ``image`` is sharp enough to process.

        Args:
            image: BGR (or grayscale) image array.

        Returns:
            A :class:`QualityResult` with the blur score and a pass/fail flag.
        """

        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        acceptable = blur_score >= self._blur_threshold

        if not acceptable:
            logger.info(
                "Image rejected as blurry (score={:.1f} < {:.1f})",
                blur_score,
                self._blur_threshold,
            )
        return QualityResult(is_acceptable=acceptable, blur_score=blur_score)
