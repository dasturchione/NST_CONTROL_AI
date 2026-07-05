"""Centralised logging configuration built on top of Loguru."""

import sys

from loguru import logger

from app.core.config import settings

_configured = False


def setup_logging() -> None:
    """Configure application logging.

    Idempotent: repeated calls (e.g. during test collection or reload)
    do not stack duplicate sinks. Logs are emitted both to stderr and to
    a rotating file under :data:`settings.LOG_DIR`.
    """

    global _configured
    if _configured:
        return

    settings.LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.LOG_LEVEL,
        backtrace=False,
        diagnose=False,
    )
    logger.add(
        settings.LOG_DIR / "ocrai.log",
        rotation="10 MB",
        retention="30 days",
        enqueue=True,
        level=settings.LOG_LEVEL,
    )

    _configured = True
    logger.info("Logging initialised (level={})", settings.LOG_LEVEL)
