"""Persistence of labelled samples into the YOLO dataset (dev tooling)."""

import re
import uuid
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from app.core.config import settings
from app.core.exceptions import AppError
from app.core.exceptions import InvalidImageError
from app.schemas.annotation import DatasetSplit
from app.schemas.annotation import SampleInfo
from app.schemas.annotation import SaveRequest
from app.schemas.annotation import UploadResponse
from app.schemas.annotation import YoloBox

_SAFE_NAME = re.compile(r"[^A-Za-z0-9_-]+")


class SampleNotFoundError(AppError):
    """Raised when a staged image id cannot be found."""

    status_code = 404
    message = "Staged image not found; upload it again."


class DatasetService:
    """Stages uploaded images and writes labelled samples to the dataset.

    Layout written::

        datasets/meter/images/<split>/<name>.<ext>
        datasets/meter/labels/<split>/<name>.txt
    """

    def __init__(
        self,
        dataset_dir: Path | None = None,
        staging_dir: Path | None = None,
    ) -> None:
        self._dataset_dir = dataset_dir or settings.DATASET_DIR
        self._staging_dir = staging_dir or settings.ANNOTATION_STAGING_DIR

    def stage_upload(self, filename: str, content: bytes) -> UploadResponse:
        """Validate and stage an uploaded image, returning its dimensions.

        Args:
            filename: Original client filename (used for the extension).
            content: Raw image bytes.

        Returns:
            An :class:`UploadResponse` with a staging id and image size.

        Raises:
            InvalidImageError: If the bytes cannot be decoded as an image.
        """

        suffix = Path(filename).suffix.lower()
        if suffix not in settings.ALLOWED_EXTENSIONS:
            raise InvalidImageError(f"Unsupported extension: {suffix!r}.")

        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise InvalidImageError()

        height, width = image.shape[:2]
        image_id = uuid.uuid4().hex
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        staged = self._staging_dir / f"{image_id}{suffix}"
        staged.write_bytes(content)

        logger.info("Staged annotation image {} ({}x{})", staged.name, width, height)
        return UploadResponse(
            image_id=image_id, filename=staged.name, width=width, height=height
        )

    def save_sample(self, request: SaveRequest) -> tuple[Path, Path]:
        """Move a staged image into the dataset and write its label file.

        Args:
            request: The save request with image id, name, split and boxes.

        Returns:
            The ``(image_path, label_path)`` written.

        Raises:
            SampleNotFoundError: If the staged image id does not exist.
        """

        staged = self._find_staged(request.image_id)
        name = self._safe_name(request.name)

        img_dir = self._dataset_dir / "images" / request.split.value
        lbl_dir = self._dataset_dir / "labels" / request.split.value
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        name = self._unique_name(name, img_dir, staged.suffix)
        image_path = img_dir / f"{name}{staged.suffix}"
        label_path = lbl_dir / f"{name}.txt"

        image_path.write_bytes(staged.read_bytes())
        label_path.write_text(self._render_labels(request.boxes), encoding="utf-8")
        staged.unlink(missing_ok=True)

        logger.info(
            "Saved sample {} ({} boxes) to {}",
            name,
            len(request.boxes),
            request.split.value,
        )
        return image_path, label_path

    def count_samples(self) -> dict[str, int]:
        """Return the number of label files per split."""

        counts: dict[str, int] = {}
        for split in DatasetSplit:
            lbl_dir = self._dataset_dir / "labels" / split.value
            counts[split.value] = (
                len(list(lbl_dir.glob("*.txt"))) if lbl_dir.exists() else 0
            )
        return counts

    def list_samples(self) -> list[SampleInfo]:
        """List every labelled sample with its boxes, across all splits."""

        samples: list[SampleInfo] = []
        for split in DatasetSplit:
            lbl_dir = self._dataset_dir / "labels" / split.value
            img_dir = self._dataset_dir / "images" / split.value
            if not lbl_dir.exists():
                continue
            for label in sorted(lbl_dir.glob("*.txt")):
                image = self._find_image(img_dir, label.stem)
                if image is None:
                    continue  # orphan label without an image
                samples.append(
                    SampleInfo(
                        name=label.stem,
                        split=split,
                        image_url=f"image/{split.value}/{image.name}",
                        boxes=self._parse_labels(label),
                    )
                )
        return samples

    def get_image_path(self, split: DatasetSplit, filename: str) -> Path:
        """Resolve a dataset image path, guarding against path traversal.

        Raises:
            SampleNotFoundError: If the image does not exist.
        """

        safe = Path(filename).name  # strip any directory components
        path = self._dataset_dir / "images" / split.value / safe
        if not path.is_file():
            raise SampleNotFoundError()
        return path

    def delete_sample(self, split: DatasetSplit, name: str) -> None:
        """Delete a sample's image and label files.

        Raises:
            SampleNotFoundError: If the label file does not exist.
        """

        safe = self._safe_name(name)
        lbl_dir = self._dataset_dir / "labels" / split.value
        img_dir = self._dataset_dir / "images" / split.value

        label = lbl_dir / f"{safe}.txt"
        if not label.is_file():
            raise SampleNotFoundError()
        label.unlink()

        image = self._find_image(img_dir, safe)
        if image is not None:
            image.unlink(missing_ok=True)
        logger.info("Deleted sample {} from {}", safe, split.value)

    # --- helpers --------------------------------------------------------

    def _find_staged(self, image_id: str) -> Path:
        safe_id = self._safe_name(image_id)
        matches = list(self._staging_dir.glob(f"{safe_id}.*"))
        if not matches:
            raise SampleNotFoundError()
        return matches[0]

    @staticmethod
    def _safe_name(name: str) -> str:
        """Sanitise a user-supplied name to prevent path traversal."""

        stem = Path(name).stem
        cleaned = _SAFE_NAME.sub("_", stem).strip("_")
        return cleaned or uuid.uuid4().hex

    @staticmethod
    def _unique_name(name: str, img_dir: Path, suffix: str) -> str:
        """Append a counter if ``name`` already exists in ``img_dir``."""

        candidate = name
        index = 1
        while (img_dir / f"{candidate}{suffix}").exists():
            candidate = f"{name}_{index}"
            index += 1
        return candidate

    @staticmethod
    def _render_labels(boxes: list[YoloBox]) -> str:
        return "\n".join(box.to_line() for box in boxes) + "\n"

    @staticmethod
    def _find_image(img_dir: Path, stem: str) -> Path | None:
        """Find the image file matching ``stem`` (any allowed extension)."""

        for ext in settings.ALLOWED_EXTENSIONS:
            candidate = img_dir / f"{stem}{ext}"
            if candidate.is_file():
                return candidate
        return None

    @staticmethod
    def _parse_labels(label_path: Path) -> list[YoloBox]:
        """Parse a YOLO label file into boxes, skipping malformed lines."""

        boxes: list[YoloBox] = []
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                cls, xc, yc, w, h = parts
                boxes.append(
                    YoloBox(cls=int(cls), xc=float(xc), yc=float(yc), w=float(w), h=float(h))
                )
            except (ValueError, TypeError):
                continue
        return boxes
