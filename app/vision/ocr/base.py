"""Abstractions for optical character recognition of meter readings."""

from abc import ABC
from abc import abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OcrResult:
    """Raw text recognised from a meter image."""

    text: str
    confidence: float


class OcrEngine(ABC):
    """Recognises the numeric reading from a preprocessed meter image."""

    @abstractmethod
    def read(self, image: np.ndarray) -> OcrResult:
        """Recognise text from ``image``.

        Args:
            image: Preprocessed (grayscale or BGR) meter crop.

        Returns:
            The recognised text and an associated confidence in ``[0, 1]``.
        """
        raise NotImplementedError
