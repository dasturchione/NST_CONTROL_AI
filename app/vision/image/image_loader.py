from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from app.core.exceptions import InvalidImageError


class ImageLoader:
    """Loads image files from disk into NumPy arrays."""

    def load(self, image_path: Path) -> np.ndarray:
        """Decode an image file into a BGR NumPy array.

        Args:
            image_path: Path to the image file on disk.

        Returns:
            The decoded image as an ``(H, W, 3)`` BGR array.

        Raises:
            InvalidImageError: If the file is missing or cannot be decoded.
        """

        # cv2.imread cannot open non-ASCII paths on Windows, so read the
        # bytes ourselves and decode from a buffer instead.
        try:
            buffer = np.fromfile(str(image_path), dtype=np.uint8)
        except OSError as exc:
            logger.warning("Cannot read image file {}: {}", image_path, exc)
            raise InvalidImageError() from exc

        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            logger.warning("Failed to decode image at {}", image_path)
            raise InvalidImageError()

        return image
