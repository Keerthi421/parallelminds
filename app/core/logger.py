import logging
import sys

from app.core.config import settings


def setup_logger() -> logging.Logger:
    """Configures structured logging for the application."""
    logger = logging.getLogger("parallel-minds")
    logger.setLevel(settings.LOG_LEVEL.upper())

    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s in %(module)s: %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


logger = setup_logger()
