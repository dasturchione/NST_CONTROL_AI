"""Preprocessing abstractions applied to a cropped meter region."""

from abc import ABC
from abc import abstractmethod

import numpy as np


class PreprocessStep(ABC):
    """A single, composable image-preprocessing transformation."""

    @abstractmethod
    def apply(self, image: np.ndarray) -> np.ndarray:
        """Return a transformed copy of ``image``."""
        raise NotImplementedError


class PreprocessingPipeline:
    """Applies an ordered sequence of :class:`PreprocessStep` transforms."""

    def __init__(self, steps: list[PreprocessStep] | None = None) -> None:
        self._steps = steps or []

    def run(self, image: np.ndarray) -> np.ndarray:
        """Apply every configured step in order.

        Args:
            image: The cropped meter region (BGR).

        Returns:
            The preprocessed image ready for OCR.
        """

        result = image
        for step in self._steps:
            result = step.apply(result)
        return result
