"""Logging configuration that avoids request and credential content."""

from __future__ import annotations

import logging
from pathlib import Path

from sentinel_ai.config import Settings, ConfigurationError


def configure_logging(settings: Settings) -> None:
    level = getattr(logging, settings.logging_level)
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if settings.logging_path:
        target = settings.logging_path.resolve()
        allowed_roots = (settings.workspace.resolve(), settings.state_directory.resolve())
        if not any(target == root or root in target.parents for root in allowed_roots):
            raise ConfigurationError("SENTINEL_LOG_FILE must be inside the configured workspace or state directory.")
        target.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(target, encoding="utf-8"))
    logging.basicConfig(level=level, handlers=handlers, format="%(asctime)s %(levelname)s %(name)s %(message)s", force=True)
