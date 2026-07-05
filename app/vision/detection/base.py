"""Abstractions for water-meter detection."""

from abc import ABC
from abc import abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates.

    Coordinates are clamped by callers to the image bounds. ``x1/y1`` is the
    top-left corner, ``x2/y2`` the bottom-right (exclusive) corner.
    """

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


@dataclass(frozen=True)
class Detection:
    """A single detected water meter."""

    box: BoundingBox
    confidence: float


class MeterDetector(ABC):
    """Locates water meters within an image."""

    @property
    def asserts_presence(self) -> bool:
        """Whether a returned detection is real evidence a meter is present.

        Real detectors (YOLO) assert presence: a detection means a meter was
        genuinely located. Passthrough "detectors" do not — they just return
        the whole frame — so ``meter_found`` must instead be inferred from a
        successful reading. Defaults to ``False``.
        """

        return False

    @abstractmethod
    def detect(self, image: np.ndarray) -> Detection | None:
        """Detect the most likely water meter in ``image``.

        Args:
            image: BGR image array.

        Returns:
            The best :class:`Detection`, or ``None`` if no meter was found.
        """
        raise NotImplementedError
