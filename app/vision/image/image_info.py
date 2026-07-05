from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImageInfo:
    """Basic geometric metadata about a decoded image."""

    width: int
    height: int
    channels: int


class ImageInspector:
    """Extracts geometric metadata from a decoded image array."""

    def inspect(self, image: np.ndarray) -> ImageInfo:
        """Return the width, height and channel count of an image.

        Handles both grayscale (2-D) and colour (3-D) arrays.

        Args:
            image: Decoded image as a NumPy array.

        Returns:
            An :class:`ImageInfo` describing the image dimensions.
        """

        height, width = image.shape[:2]
        channels = image.shape[2] if image.ndim == 3 else 1

        return ImageInfo(width=width, height=height, channels=channels)
