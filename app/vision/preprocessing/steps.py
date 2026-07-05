"""Concrete preprocessing steps for meter OCR.

Only lightweight, dependency-free steps are provided in Bosqich 1. Perspective
correction and adaptive thresholding tuned for LCD/mechanical dials are added
in Bosqich 2 once real meter crops are available.
"""

import cv2
import numpy as np

from app.vision.preprocessing.base import PreprocessStep


class ToGrayscale(PreprocessStep):
    """Convert a BGR image to single-channel grayscale."""

    def apply(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class Denoise(PreprocessStep):
    """Reduce sensor noise while preserving digit edges."""

    def __init__(self, diameter: int = 5, sigma: float = 50.0) -> None:
        self._diameter = diameter
        self._sigma = sigma

    def apply(self, image: np.ndarray) -> np.ndarray:
        return cv2.bilateralFilter(image, self._diameter, self._sigma, self._sigma)
