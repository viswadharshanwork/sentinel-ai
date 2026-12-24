"""Small provider factory shared by Sentinel's resilient model invocation path."""

from __future__ import annotations

import importlib
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from sentinel_ai.security.secret_scanner import scan_secrets


class MissingProviderKeyError(ValueError):
    """Raised when an explicitly selected provider has no configured credential."""


class ModelProviderError(RuntimeError):
    """Sanitized provider failure with stable, provider-neutral diagnostic fields."""

    def __init__(self, provider: str, category: str, message: str, *, status_code: int | None = None, provider_code: str | None = None):
        super().__init__(message)
        self.provider = provider
        self.category = category
        self.status_code = status_code
        self.provider_code = provider_code


def _load_project_env() -> None:
    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)


def _openai_class():
    """Import the optional-at-test-time adapter only when OpenAI is selected."""
    module = importlib.import_module("langchain_openai")
    return module.ChatOpenAI


def _status_code(error: Exception) -> int | None:
    candidates = [getattr(error, "status_code", None)]
    response = getattr(error, "response", None)
    candidates.append(getattr(response, "status_code", None))
    code = getattr(error, "code", None)
    if callable(code):
        try:
            code = code()
        except Exception:
            code = None
    candidates.append(code)
    for value in candidates:
        try:
            status = int(value)
        except (TypeError, ValueError):
            continue
        if 100 <= status <= 599:
            return status
    return None


def normalize_provider_error(provider: str, error: Exception) -> ModelProviderError:
    """Map provider exceptions to safe categories, status, and an allowlisted code."""
    provider_name = provider.casefold() if provider in {"gemini", "openai"} else "model"
    status = _status_code(error)
    raw_code = getattr(error, "provider_code", None)
    if not isinstance(raw_code, str):
        raw_code = getattr(error, "code", None)
        if callable(raw_code):
            try:
                raw_code = raw_code()
            except Exception:
                raw_code = None
    provider_code = raw_code.strip()[:64] if isinstance(raw_code, str) else None
    if provider_code and (not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", provider_code) or scan_secrets(provider_code)):
        provider_code = None

    class_name = type(error).__name__.casefold()
    if isinstance(error, TimeoutError) or "timeout" in class_name:
        category, description = "timeout", "request timed out"
    elif isinstance(error, ConnectionError) or "connection" in class_name or "network" in class_name:
        category, description = "network", "network connection failed"
    elif status in {400, 422}:
        category, description = "invalid_request", "request was rejected as invalid"
    elif status in {401, 403}:
        category, description = "authentication", "authentication or permission failed"
    elif status == 404:
        category, description = "model_not_found", "configured model was not found"
    elif status == 429:
        category, description = "rate_limit", "provider rate limit or quota was reached"
    elif status is not None and status >= 500:
        category, description = "provider_error", "provider server error"
    else:
        category, description = "provider_error", "provider request failed"

    detail = f"{provider_name.capitalize()} {description}"
    if status is not None:
        detail += f" (HTTP {status}"
        if provider_code:
            detail += f", code {provider_code}"
        detail += ")"
    elif provider_code:
        detail += f" (code {provider_code})"
    return ModelProviderError(provider_name, category, detail + ".", status_code=status, provider_code=provider_code)


class _ProviderModel:
    """Normalize invocation signature while preserving LangChain AIMessage outputs."""

    def __init__(self, provider: str, model_name: str, timeout_seconds: float, api_key: str, client: Any = None):
        self.provider = provider
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key
        self.client = client

    def invoke(self, prompt: str, *, timeout: float | None = None) -> Any:
        attempt_timeout = max(0.001, min(timeout or self.timeout_seconds, self.timeout_seconds))
        try:
            if self.provider == "openai":
                client = _openai_class()(
                    model=self.model_name,
                    api_key=self.api_key,
                    timeout=attempt_timeout,
                    max_retries=0,
                )
                return client.invoke(prompt)
            return self.client.invoke(prompt, timeout=attempt_timeout)
        except ModelProviderError:
            raise
        except Exception as error:
            raise normalize_provider_error(self.provider, error) from None


def create_model(provider: str, model_name: str, timeout_seconds: float):
    """Create a Gemini or OpenAI chat adapter; credential errors never include values."""
    _load_project_env()
    selected = provider.casefold() if isinstance(provider, str) else ""
    if selected not in {"gemini", "openai"}:
        raise ValueError("Model provider must be gemini or openai.")
    if not isinstance(model_name, str) or not model_name.strip() or len(model_name) > 128:
        raise ValueError("A valid model identifier is required.")
    if not isinstance(timeout_seconds, (int, float)) or timeout_seconds <= 0:
        raise ValueError("Model timeout must be greater than zero.")
    key_name = "GOOGLE_API_KEY" if selected == "gemini" else "OPENAI_API_KEY"
    api_key = os.environ.get(key_name, "").strip()
    if not api_key:
        raise MissingProviderKeyError(f"{key_name} is missing. Set it in the project .env or process environment.")
    client = None
    if selected == "gemini":
        client = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )
    return _ProviderModel(selected, model_name, float(timeout_seconds), api_key, client)
