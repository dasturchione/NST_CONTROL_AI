"""Application-wide exception types and FastAPI exception handlers.

Domain and infrastructure errors are represented as subclasses of
:class:`AppError`. Each carries an HTTP status code and a client-safe
message so that the API layer can translate them into consistent
JSON responses without leaking internal details.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi import Request
from fastapi import status
from fastapi.responses import JSONResponse
from loguru import logger

from app.schemas.common import ApiResponse


class AppError(Exception):
    """Base class for all expected application errors.

    Attributes:
        message: Client-safe, human-readable error description.
        status_code: HTTP status code the API should respond with.
    """

    status_code: int = status.HTTP_400_BAD_REQUEST
    message: str = "Unexpected application error."

    def __init__(self, message: str | None = None) -> None:
        if message is not None:
            self.message = message
        super().__init__(self.message)


class InvalidImageError(AppError):
    """Raised when an uploaded file is missing, corrupt or unreadable."""

    status_code = 422
    message = "The uploaded image is invalid or could not be read."


class UnsupportedFileError(AppError):
    """Raised when the file type or size is not allowed."""

    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    message = "The uploaded file type or size is not supported."


class MeterNotFoundError(AppError):
    """Raised when no water meter can be located in the image."""

    status_code = 422
    message = "No water meter was detected in the image."


class ModelUnavailableError(AppError):
    """Raised when the AI model required to serve a request is not loaded.

    Typically means the trained weights file is missing or a required ML
    dependency is not installed. Returned as a 503 so callers can retry
    once the service is properly provisioned.
    """

    status_code = 503
    message = "The AI model is not available. Check that the weights are installed."


def _error_response(status_code: int, message: str) -> JSONResponse:
    """Build a uniform JSON error response body."""

    payload = ApiResponse(success=False, message=message, data=None)
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global exception handlers to the FastAPI application.

    Args:
        app: The FastAPI instance to register handlers on.
    """

    @app.exception_handler(AppError)
    async def _handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        logger.warning("Handled application error: {}", exc.message)
        return _error_response(exc.status_code, exc.message)

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server error: {}", exc)
        return _error_response(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "An internal server error occurred.",
        )
