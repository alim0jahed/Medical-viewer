"""
core/logger.py
==============
Centralised logging configuration using Loguru.

Usage:
    from core.logger import get_logger
    log = get_logger(__name__)
    log.info("Hello from {module}", module=__name__)
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logging(
    level: str = "INFO",
    log_to_file: bool = True,
    log_dir: Path = Path.home() / ".medical_viewer" / "logs",
    rotation: str = "10 MB",
    retention: str = "7 days",
) -> None:
    """
    Configure Loguru sinks for console and optional file output.

    Parameters
    ----------
    level:
        Minimum log level (DEBUG / INFO / WARNING / ERROR / CRITICAL).
    log_to_file:
        Whether to also write structured logs to a rotating file.
    log_dir:
        Directory where log files are stored.
    rotation:
        Loguru rotation rule (e.g. "10 MB", "1 day").
    retention:
        Loguru retention rule (e.g. "7 days").
    """
    # Remove Loguru's default handler before adding our own
    logger.remove()

    # ── Console sink ────────────────────────────────────────────────────────
    logger.add(
        sys.stderr,
        level=level,
        colorize=True,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>"
        ),
        backtrace=True,
        diagnose=True,
    )

    # ── File sink ───────────────────────────────────────────────────────────
    if log_to_file:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = log_dir / "medical_viewer_{time:YYYY-MM-DD}.log"
        logger.add(
            str(log_file),
            level=level,
            rotation=rotation,
            retention=retention,
            compression="zip",
            format=(
                "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
                "{level: <8} | "
                "{name}:{function}:{line} - {message}"
            ),
            backtrace=True,
            diagnose=True,
            enqueue=True,  # Non-blocking writes from background threads
        )

    logger.info("Logging initialised — level={}", level)


def get_logger(name: str) -> "logger":  # type: ignore[valid-type]
    """
    Return a logger bound to *name* (typically ``__name__``).

    Example
    -------
    >>> log = get_logger(__name__)
    >>> log.debug("Loading slice {idx}", idx=42)
    """
    return logger.bind(name=name)
