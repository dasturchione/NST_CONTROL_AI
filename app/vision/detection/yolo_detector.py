"""Ultralytics YOLO-based water-meter detector (Bosqich 2).

The heavy ``ultralytics`` dependency is imported lazily so the application can
run with the passthrough detector without it installed. The model is loaded
once at construction time (during app startup) and reused across requests.
"""

from pathlib import Path

import numpy as np
from loguru import logger

from app.vision.detection.base import BoundingBox
from app.vision.detection.base import Detection
from app.vision.detection.base import MeterDetector


class YoloMeterDetector(MeterDetector):
    """Detects the water meter using a trained YOLO model."""

    def __init__(
        self,
        weights_path: Path,
        conf_threshold: float = 0.25,
        device: str = "cpu",
    ) -> None:
        """Load the YOLO model.

        Args:
            weights_path: Path to the ``.pt`` weights file.
            conf_threshold: Minimum detection confidence to keep.
            device: Inference device, e.g. ``"cpu"`` or ``"cuda:0"``.

        Raises:
            RuntimeError: If ``ultralytics`` is not installed.
            FileNotFoundError: If the weights file does not exist.
        """

        if not weights_path.exists():
            raise FileNotFoundError(f"YOLO weights not found: {weights_path}")

        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "ultralytics is required for DETECTOR_BACKEND=yolo. "
                "Install it via requirements-ml.txt."
            ) from exc

        self._conf_threshold = conf_threshold
        self._device = device
        self._model = YOLO(str(weights_path))
        logger.info("Loaded YOLO detector from {} on {}", weights_path, device)

    @property
    def asserts_presence(self) -> bool:
        """A YOLO detection is real evidence a meter is present."""

        return True

    def detect(self, image: np.ndarray) -> Detection | None:
        """Detect the highest-confidence water meter in ``image``."""

        results = self._model.predict(
            source=image,
            conf=self._conf_threshold,
            device=self._device,
            verbose=False,
        )

        best = self._select_best_box(results)
        if best is None:
            return None

        (x1, y1, x2, y2), confidence = best
        return Detection(
            box=BoundingBox(x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2)),
            confidence=float(confidence),
        )

    @staticmethod
    def _select_best_box(results) -> tuple[tuple[float, ...], float] | None:
        """Return the top-confidence box across YOLO results, or ``None``."""

        best_conf = -1.0
        best_xyxy: tuple[float, ...] | None = None

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                conf = float(box.conf[0])
                if conf > best_conf:
                    best_conf = conf
                    best_xyxy = tuple(float(v) for v in box.xyxy[0])

        if best_xyxy is None:
            return None
        return best_xyxy, best_conf
