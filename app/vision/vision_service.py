"""Vision service — orchestrates the image inspection step.

For Bosqich 0 this only loads and inspects the image. Detection,
preprocessing, OCR and validation stages will be added to the meter
reading pipeline in later bosqichlar.
"""

from pathlib import Path

from app.vision.image.image_info import ImageInfo
from app.vision.image.image_info import ImageInspector
from app.vision.image.image_loader import ImageLoader


class VisionService:
    """Coordinates low-level image modules.

    Dependencies are injected so that individual components can be
    replaced or mocked in tests.
    """

    def __init__(
        self,
        loader: ImageLoader | None = None,
        inspector: ImageInspector | None = None,
    ) -> None:
        self._loader = loader or ImageLoader()
        self._inspector = inspector or ImageInspector()

    def inspect(self, path: Path) -> ImageInfo:
        """Load an image from disk and return its geometric metadata.

        Args:
            path: Path to the stored image file.

        Returns:
            An :class:`ImageInfo` describing the image.

        Raises:
            InvalidImageError: If the image cannot be loaded.
        """

        image = self._loader.load(path)
        return self._inspector.inspect(image)
