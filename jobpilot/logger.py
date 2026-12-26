"""Structured logging to data/run.log and console."""

from __future__ import annotations

import logging
from pathlib import Path

from jobpilot.config import DEFAULT_PROJECT_ROOT, resolve_path


def setup_logger(
    log_path: str | Path = "data/run.log",
    project_root: Path | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure and return the shared 'jobpilot' logger."""
    logger = logging.getLogger("jobpilot")
    logger.setLevel(level)

    resolved_log = resolve_path(log_path, project_root or DEFAULT_PROJECT_ROOT)
    resolved_log.parent.mkdir(parents=True, exist_ok=True)

    # Avoid duplicate handlers across repeated CLI calls in the same process.
    existing_files = {
        getattr(h, "baseFilename", None) for h in logger.handlers if isinstance(h, logging.FileHandler)
    }
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if str(resolved_log) not in existing_files:
        # Close stale file handlers if log path changed (e.g. in tests).
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                h.close()
                logger.removeHandler(h)
        file_handler = logging.FileHandler(resolved_log, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    logger.propagate = False
    return logger


def get_logger(name: str = "jobpilot") -> logging.Logger:
    """Get a child logger under 'jobpilot'."""
    if name == "jobpilot" or name.startswith("jobpilot."):
        return logging.getLogger(name)
    return logging.getLogger(f"jobpilot.{name}")
