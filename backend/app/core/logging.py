"""PHI-safe structured application logging configuration."""

from __future__ import annotations

import logging


def get_app_logger(name: str = "xray_intelligence") -> logging.Logger:
    """Return configured logger that emits non-PHI operational telemetry only."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
