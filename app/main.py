from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from app.api.v1.dependencies import build_meter_reading_service
from app.api.v1.vision import router as vision_router
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logger import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup / shutdown hook.

    Heavy artifacts (YOLO, PaddleOCR) are built once here and stored on
    ``app.state`` so they are shared across requests rather than reloaded.
    """

    setup_logging()
    logger.info("Starting {} v{}", settings.APP_NAME, settings.VERSION)

    # Build the pipeline once. If the model cannot be loaded (missing weights
    # or ML deps), do NOT crash the app — record the reason so requests get a
    # clean 503 JSON error instead of the process failing to start.
    try:
        app.state.meter_reading_service = build_meter_reading_service()
        app.state.model_error = None
        logger.info("Meter reading pipeline initialised")
    except (FileNotFoundError, RuntimeError, ImportError, OSError) as exc:
        app.state.meter_reading_service = None
        app.state.model_error = str(exc)
        logger.error("Model unavailable at startup: {}", exc)

    yield
    logger.info("Shutting down {}", settings.APP_NAME)


def create_app() -> FastAPI:
    """Application factory."""

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.VERSION,
        lifespan=lifespan,
    )

    register_exception_handlers(app)
    app.include_router(vision_router, prefix=settings.API_PREFIX)

    if settings.DEV_MODE:
        # Developer annotation UI — never mounted in production.
        from app.api.v1.annotation import router as annotation_router

        app.include_router(annotation_router, prefix=settings.API_PREFIX)
        logger.warning("DEV_MODE on: dev dashboard at {}/dev", settings.API_PREFIX)

    @app.get("/")
    async def root() -> dict[str, str]:
        return {"service": settings.APP_NAME, "version": settings.VERSION}

    return app


app = create_app()
