from enum import Enum
from pathlib import Path

from pydantic_settings import BaseSettings
from pydantic_settings import SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent


class DetectorBackend(str, Enum):
    """Selectable meter-detection implementations."""

    PASSTHROUGH = "passthrough"  # no detection; use the whole frame
    YOLO = "yolo"  # trained Ultralytics YOLO model


class OcrBackend(str, Enum):
    """Selectable OCR implementations."""

    STUB = "stub"  # returns nothing; for skeleton testing
    RAPID = "rapid"  # RapidOCR (PP-OCR models on onnxruntime, no paddlepaddle)
    PADDLE = "paddle"  # PaddleOCR (requires paddlepaddle)


class Settings(BaseSettings):
    """Application configuration loaded from environment / ``.env``."""

    APP_NAME: str = "OCRAI"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api/v1"

    UPLOAD_DIR: Path = BASE_DIR / "uploads"
    MODEL_DIR: Path = BASE_DIR / "models"
    LOG_DIR: Path = BASE_DIR / "logs"

    # --- Developer tooling ----------------------------------------------
    # When True, the annotation UI router is mounted. Never enable in prod.
    DEV_MODE: bool = False
    DATASET_DIR: Path = BASE_DIR / "datasets" / "meter"
    ANNOTATION_STAGING_DIR: Path = BASE_DIR / "datasets" / "meter" / "_staging"

    # Upload constraints
    MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024  # 10 MB
    ALLOWED_CONTENT_TYPES: tuple[str, ...] = (
        "image/jpeg",
        "image/png",
        "image/webp",
    )
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")

    # --- Pipeline backend selection -------------------------------------
    DETECTOR_BACKEND: DetectorBackend = DetectorBackend.PASSTHROUGH
    OCR_BACKEND: OcrBackend = OcrBackend.STUB

    # YOLO detector settings
    YOLO_WEIGHTS: Path = BASE_DIR / "models" / "weights" / "meter_yolo.pt"
    YOLO_CONF_THRESHOLD: float = 0.25
    YOLO_DEVICE: str = "cpu"  # "cpu" or "cuda:0"

    # PaddleOCR settings
    PADDLE_LANG: str = "en"
    PADDLE_USE_GPU: bool = False

    # --- Validation / rejection thresholds ------------------------------
    # Minimum accepted final confidence (detection x OCR). Below this the
    # reading is rejected rather than returned as an approximation.
    CONFIDENCE_THRESHOLD: float = 0.80
    # Minimum OCR confidence for a reading to be considered at all.
    OCR_MIN_CONFIDENCE: float = 0.50
    # Minimum sharpness (variance of Laplacian). Below this the image is
    # rejected as too blurry. Larger = stricter.
    BLUR_THRESHOLD: float = 60.0

    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()
