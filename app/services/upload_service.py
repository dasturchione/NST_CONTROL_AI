"""Secure handling of uploaded image files."""

import uuid
from pathlib import Path

import aiofiles
from fastapi import UploadFile
from loguru import logger

from app.core.config import settings
from app.core.exceptions import UnsupportedFileError

# Read the upload in bounded chunks to avoid loading huge files into memory.
_CHUNK_SIZE = 1024 * 1024  # 1 MB


class UploadService:
    """Validates and persists uploaded images to the configured directory.

    A random, server-generated filename is used to prevent path traversal
    and to avoid collisions between concurrent uploads.
    """

    def __init__(self, upload_dir: Path | None = None) -> None:
        self._upload_dir = upload_dir or settings.UPLOAD_DIR

    def _validate_metadata(self, file: UploadFile) -> str:
        """Validate content type and extension; return the safe extension.

        Raises:
            UnsupportedFileError: If the content type or extension is not allowed.
        """

        if file.content_type not in settings.ALLOWED_CONTENT_TYPES:
            raise UnsupportedFileError(
                f"Unsupported content type: {file.content_type!r}."
            )

        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in settings.ALLOWED_EXTENSIONS:
            raise UnsupportedFileError(
                f"Unsupported file extension: {suffix!r}."
            )

        return suffix

    async def save(self, file: UploadFile) -> Path:
        """Validate and persist an uploaded image.

        Args:
            file: The incoming multipart upload.

        Returns:
            The path to the stored file.

        Raises:
            UnsupportedFileError: If the file type or size is not allowed.
        """

        suffix = self._validate_metadata(file)

        self._upload_dir.mkdir(parents=True, exist_ok=True)
        path = self._upload_dir / f"{uuid.uuid4().hex}{suffix}"

        written = 0
        async with aiofiles.open(path, "wb") as out:
            while chunk := await file.read(_CHUNK_SIZE):
                written += len(chunk)
                if written > settings.MAX_UPLOAD_SIZE:
                    await out.close()
                    path.unlink(missing_ok=True)
                    raise UnsupportedFileError(
                        "File exceeds the maximum allowed size of "
                        f"{settings.MAX_UPLOAD_SIZE} bytes."
                    )
                await out.write(chunk)

        logger.info("Stored upload {} ({} bytes)", path.name, written)
        return path
