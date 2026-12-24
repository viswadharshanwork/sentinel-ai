"""Centralized, validated runtime settings for Sentinel AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ConfigurationError(ValueError):
    """Raised when a runtime setting is malformed or outside its safe bounds."""


def _integer(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigurationError(f"{name} must be an integer from {minimum} to {maximum}.") from None
    if not minimum <= value <= maximum:
        raise ConfigurationError(f"{name} must be from {minimum} to {maximum}.")
    return value


def _seconds(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ConfigurationError(f"{name} must be a number from {minimum:g} to {maximum:g} seconds.") from None
    if not minimum <= value <= maximum:
        raise ConfigurationError(f"{name} must be from {minimum:g} to {maximum:g} seconds.")
    return value


@dataclass(frozen=True)
class Settings:
    model: str
    fallback_model: str
    model_provider: str
    fallback_provider: str
    openai_model: str
    fallback_model_override: str
    model_attempt_timeout_seconds: float
    model_request_timeout_seconds: float
    model_attempts: int
    retry_backoff_seconds: float
    specialist_retries: int
    max_concurrency: int
    workspace: Path
    memory_database: Path | None
    state_directory: Path
    database_timeout_seconds: float
    execution_timeout_seconds: int
    max_recovery_retries: int
    max_replans: int
    max_tasks_per_plan: int
    logging_level: str
    logging_path: Path | None
    model_api_key_configured: bool
    fallback_api_key_configured: bool
    dashboard_token_configured: bool
    dashboard_port: int


def load_settings(*, load_env: bool = True) -> Settings:
    """Load project .env compatibly and reject invalid non-secret settings."""
    if load_env:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    fallback = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
    for name, value in (("GEMINI_MODEL", model), ("GEMINI_FALLBACK_MODEL", fallback)):
        if not value or len(value) > 128 or any(char.isspace() for char in value):
            raise ConfigurationError(f"{name} must be a non-empty model identifier without whitespace.")
    model_provider = os.getenv("SENTINEL_MODEL_PROVIDER", "gemini").strip().casefold()
    fallback_provider = os.getenv("SENTINEL_FALLBACK_PROVIDER", "gemini").strip().casefold()
    valid_providers = {"gemini", "openai"}
    if model_provider not in valid_providers:
        raise ConfigurationError("SENTINEL_MODEL_PROVIDER must be gemini or openai.")
    if fallback_provider not in valid_providers:
        raise ConfigurationError("SENTINEL_FALLBACK_PROVIDER must be gemini or openai.")
    openai_model = os.getenv("OPENAI_MODEL", "").strip()
    fallback_model_override = os.getenv("SENTINEL_FALLBACK_MODEL", "").strip()
    for name, value in (("OPENAI_MODEL", openai_model), ("SENTINEL_FALLBACK_MODEL", fallback_model_override)):
        if value and (len(value) > 128 or any(char.isspace() for char in value)):
            raise ConfigurationError(f"{name} must be a model identifier without whitespace (max 128 characters).")
    if model_provider == "openai" and not openai_model:
        raise ConfigurationError("OPENAI_MODEL must be configured when SENTINEL_MODEL_PROVIDER=openai.")
    if fallback_provider == "openai" and not (fallback_model_override or openai_model):
        raise ConfigurationError("Set SENTINEL_FALLBACK_MODEL or OPENAI_MODEL for an OpenAI fallback.")
    level = os.getenv("SENTINEL_LOG_LEVEL", "INFO").upper().strip()
    if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigurationError("SENTINEL_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL.")
    workspace = Path(os.getenv("SENTINEL_WORKSPACE", str(PROJECT_ROOT / "sentinel_workspace"))).expanduser()
    if not workspace.is_absolute():
        workspace = PROJECT_ROOT / workspace
    database_raw = os.getenv("SENTINEL_MEMORY_DATABASE", "").strip()
    database = Path(database_raw).expanduser() if database_raw else None
    if database is not None and not database.is_absolute():
        database = PROJECT_ROOT / database
    log_raw = os.getenv("SENTINEL_LOG_FILE", "").strip()
    log_path = Path(log_raw).expanduser() if log_raw else None
    if log_path is not None and not log_path.is_absolute():
        log_path = PROJECT_ROOT / log_path
    state_directory = Path(os.getenv("SENTINEL_STATE_DIRECTORY", str(PROJECT_ROOT / ".sentinel-ai"))).expanduser()
    if not state_directory.is_absolute():
        state_directory = PROJECT_ROOT / state_directory
    return Settings(
        model=model,
        fallback_model=fallback,
        model_provider=model_provider,
        fallback_provider=fallback_provider,
        openai_model=openai_model,
        fallback_model_override=fallback_model_override,
        model_attempt_timeout_seconds=_seconds("GEMINI_ATTEMPT_TIMEOUT_SECONDS", 30.0, 1.0, 300.0),
        model_request_timeout_seconds=_seconds("GEMINI_REQUEST_TIMEOUT_SECONDS", 120.0, 1.0, 1800.0),
        model_attempts=_integer("GEMINI_MAX_ATTEMPTS", 3, 1, 8),
        retry_backoff_seconds=_seconds("GEMINI_RETRY_BACKOFF_SECONDS", 1.0, 0.0, 60.0),
        specialist_retries=_integer("SENTINEL_SPECIALIST_RETRIES", 1, 0, 3),
        max_concurrency=_integer("SENTINEL_AGENT_MAX_CONCURRENCY", 3, 1, 4),
        workspace=workspace,
        memory_database=database,
        state_directory=state_directory,
        database_timeout_seconds=_seconds("SENTINEL_DATABASE_TIMEOUT_SECONDS", 10.0, 0.1, 120.0),
        execution_timeout_seconds=_integer("SENTINEL_EXECUTION_TIMEOUT_SECONDS", 900, 1, 86400),
        max_recovery_retries=_integer("SENTINEL_MAX_RECOVERY_RETRIES", 2, 0, 8),
        max_replans=_integer("SENTINEL_MAX_REPLANS", 3, 0, 10),
        max_tasks_per_plan=_integer("SENTINEL_MAX_TASKS_PER_PLAN", 5, 1, 20),
        logging_level=level,
        logging_path=log_path,
        model_api_key_configured=bool(os.getenv("OPENAI_API_KEY" if model_provider == "openai" else "GOOGLE_API_KEY", "").strip()),
        fallback_api_key_configured=bool(os.getenv("OPENAI_API_KEY" if fallback_provider == "openai" else "GOOGLE_API_KEY", "").strip()),
        dashboard_token_configured=bool(os.getenv("SENTINEL_DASHBOARD_TOKEN", "").strip()),
        dashboard_port=_integer("SENTINEL_DASHBOARD_PORT", 8765, 1024, 65535),
    )


def validate_startup() -> Settings:
    settings = load_settings()
    if settings.workspace.exists() and not settings.workspace.is_dir():
        raise ConfigurationError("SENTINEL_WORKSPACE must refer to a directory.")
    if settings.workspace.is_symlink() or getattr(settings.workspace, "is_junction", lambda: False)():
        raise ConfigurationError("SENTINEL_WORKSPACE cannot be a symlink or junction.")
    if settings.state_directory.exists() and (not settings.state_directory.is_dir() or settings.state_directory.is_symlink()):
        raise ConfigurationError("SENTINEL_STATE_DIRECTORY must be a real directory.")
    return settings
