"""Configuration and resilient invocation for Sentinel AI's Gemini chat model."""

import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from sentinel_ai.config import load_settings
from sentinel_ai import model_providers

DEFAULT_MODEL = "gemini-3.8-flash"
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"
_INITIAL_SETTINGS = load_settings()
MAX_ATTEMPTS = _INITIAL_SETTINGS.model_attempts
ATTEMPT_TIMEOUT_SECONDS = _INITIAL_SETTINGS.model_attempt_timeout_seconds
MAX_REQUEST_SECONDS = _INITIAL_SETTINGS.model_request_timeout_seconds
INITIAL_BACKOFF_SECONDS = _INITIAL_SETTINGS.retry_backoff_seconds


class MissingAPIKeyError(ValueError):
    """Raised when the local Gemini API key is not configured."""


def _load_project_env() -> None:
    """Load the repository .env regardless of the process working directory."""
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def _model_name(env_name: str, default: str) -> str:
    return os.getenv(env_name, default).strip() or default


def create_gemini_model(model_name: str | None = None) -> ChatGoogleGenerativeAI:
    """Create a Gemini model from environment configuration."""
    _load_project_env()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "GOOGLE_API_KEY is missing. Add it to a .env file in the project root."
        )

    selected_model = model_name or _model_name("GEMINI_MODEL", DEFAULT_MODEL)
    return ChatGoogleGenerativeAI(
        model=selected_model,
        google_api_key=api_key,
        timeout=ATTEMPT_TIMEOUT_SECONDS,
        max_retries=0,
    )


ModelProviderError = model_providers.ModelProviderError


def _create_provider_model(provider: str, model_name: str):
    if provider == "gemini":
        return create_gemini_model(model_name)
    return model_providers.create_model(provider, model_name, ATTEMPT_TIMEOUT_SECONDS)


def _http_status(error: Exception) -> int | None:
    """Extract an HTTP status without relying on provider-specific exception text."""
    candidates: list[Any] = [getattr(error, "status_code", None)]
    response = getattr(error, "response", None)
    candidates.append(getattr(response, "status_code", None))

    code = getattr(error, "code", None)
    if callable(code):
        try:
            code = code()
        except Exception:
            code = None
    candidates.append(code)

    for candidate in candidates:
        if candidate is None:
            continue
        try:
            status = int(candidate)
        except (TypeError, ValueError):
            status = getattr(candidate, "value", None)
            try:
                status = int(status)
            except (TypeError, ValueError):
                continue
        if 100 <= status <= 599:
            return status
    return None


TRANSIENT_HTTP_STATUSES = {503, 504}


def _invoke_with_transient_retries(
    model: Any,
    prompt: str,
    *,
    sleep: Callable[[float], None] = time.sleep,
    random_uniform: Callable[[float, float], float] = random.uniform,
    deadline: float | None = None,
    label: str = "model",
    provider: str = "gemini",
) -> Any:
    """Invoke with bounded attempts, retrying only transient provider 503/504 errors."""
    for attempt in range(MAX_ATTEMPTS):
        remaining = ATTEMPT_TIMEOUT_SECONDS
        if deadline is not None:
            remaining = min(remaining, deadline - time.monotonic())
        if remaining <= 0:
            raise TimeoutError("Gemini request exceeded its overall time limit.")
        try:
            result = model.invoke(prompt, timeout=remaining)
            print("Receiving response...", flush=True)
            return result
        except Exception as error:
            normalized_error = error if isinstance(error, ModelProviderError) else model_providers.normalize_provider_error(provider, error)
            try:
                from sentinel_ai.monitoring.observability import emit_event
                emit_event("model", "model_api_failure", status="TIMEOUT" if normalized_error.category == "timeout" else "FAILED", retry_count=attempt, error=normalized_error)
            except Exception:
                pass
            status = normalized_error.status_code
            if status not in TRANSIENT_HTTP_STATUSES:
                raise normalized_error from None
            if attempt < MAX_ATTEMPTS - 1:
                print(
                    f"{label.capitalize()} model returned HTTP {status}; retrying "
                    f"(attempt {attempt + 2}/{MAX_ATTEMPTS}).",
                    flush=True,
                )
            if attempt == MAX_ATTEMPTS - 1:
                raise normalized_error from None
            ceiling = INITIAL_BACKOFF_SECONDS * (2**attempt)
            delay = random_uniform(0.0, ceiling)
            if deadline is not None:
                delay = min(delay, max(0.0, deadline - time.monotonic()))
            sleep(delay)

    raise RuntimeError("Gemini invocation ended unexpectedly.")


def invoke_model(prompt: str) -> Any:
    """Invoke configured provider and fallback within Sentinel's bounded retry policy."""
    _load_project_env()
    settings = load_settings(load_env=False)
    primary_provider = settings.model_provider
    primary_name = settings.model if primary_provider == "gemini" else settings.openai_model
    fallback_provider = settings.fallback_provider
    fallback_name = settings.fallback_model_override or (settings.fallback_model if fallback_provider == "gemini" else settings.openai_model)
    primary = _create_provider_model(primary_provider, primary_name)
    deadline = time.monotonic() + MAX_REQUEST_SECONDS
    print(f"Using primary {primary_provider} model '{primary_name}' (up to {MAX_ATTEMPTS} attempts)...", flush=True)

    try:
        return _invoke_with_transient_retries(primary, prompt, deadline=deadline, label="primary", provider=primary_provider)
    except Exception as primary_error:
        primary_status = _http_status(primary_error)
        if primary_status not in TRANSIENT_HTTP_STATUSES:
            raise

    if fallback_provider == primary_provider and fallback_name == primary_name:
        raise RuntimeError(
            f"{primary_provider.capitalize()} model '{primary_name}' remained unavailable after {MAX_ATTEMPTS} attempts "
            f"(HTTP {primary_status})."
        )

    print(f"Using fallback {fallback_provider} model '{fallback_name}' (up to {MAX_ATTEMPTS} attempts)...", flush=True)
    fallback = _create_provider_model(fallback_provider, fallback_name)
    try:
        return _invoke_with_transient_retries(fallback, prompt, deadline=deadline, label="fallback", provider=fallback_provider)
    except Exception as fallback_error:
        fallback_status = _http_status(fallback_error)
        if fallback_status in TRANSIENT_HTTP_STATUSES:
            raise RuntimeError(
                f"Primary {primary_provider} model '{primary_name}' and fallback {fallback_provider} model '{fallback_name}' "
                f"were unavailable after {MAX_ATTEMPTS} attempts each "
                f"(HTTP {primary_status} and {fallback_status})."
            ) from None
        raise


def invoke_gemini(prompt: str) -> Any:
    """Backward-compatible model invocation name; selects the configured provider."""
    return invoke_model(prompt)
