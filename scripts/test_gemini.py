"""Send one interactive prompt to the configured Gemini model."""

import re
from urllib.parse import urlsplit, urlunsplit

from sentinel_ai.llm_config import MissingAPIKeyError, invoke_gemini


def _status_code(exc: Exception) -> int | None:
    candidates = [getattr(exc, "status_code", None)]
    response = getattr(exc, "response", None)
    candidates.append(getattr(response, "status_code", None))
    code = getattr(exc, "code", None)
    if callable(code):
        try:
            code = code()
        except Exception:
            code = None
    candidates.append(code)
    for candidate in candidates:
        candidate = getattr(candidate, "value", candidate)
        try:
            value = int(candidate)
        except (TypeError, ValueError):
            continue
        if 100 <= value <= 599:
            return value
    return None


def _provider_code(exc: Exception) -> str:
    for source in (exc, getattr(exc, "error", None), getattr(exc, "response", None)):
        if source is None:
            continue
        for name in ("status", "reason", "error_code"):
            value = getattr(source, name, None)
            if value is not None and not callable(value):
                return str(value)[:120]
        code = getattr(source, "code", None)
        if code is not None and not callable(code) and not isinstance(code, int):
            return str(code)[:120]
    return "unavailable"


def _safe_description(exc: Exception) -> str:
    """Keep useful provider detail while removing credentials and URL query data."""
    message = str(exc) or "No provider description was supplied."
    message = re.sub(r"(?i)(key|api[_ -]?key|authorization)(\s*[=:]\s*)[^\s,;]+", r"\1\2[redacted]", message)
    message = re.sub(r"(?i)bearer\s+[^\s,;]+", "Bearer [redacted]", message)
    message = re.sub(r"https?://[^\s'\"]+", lambda match: _safe_url(match.group(0)), message)
    return " ".join(message.split())[:500]


def _safe_url(value: str) -> str:
    try:
        parts = urlsplit(value)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "[query redacted]" if parts.query else "", ""))
    except ValueError:
        return "[URL redacted]"


def _error_category(status: int | None, exc: Exception) -> str:
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower() or "deadlineexceeded" in type(exc).__name__.lower():
        return "Timeout error"
    if status == 400:
        return "Invalid request"
    if status in (401, 403):
        return "Authentication or permission issue"
    if status == 404:
        return "Model not found"
    if status == 429:
        return "Rate limit or quota"
    if status in (500, 503, 504):
        return "Provider server error"
    if isinstance(exc, (ConnectionError, OSError)) or any(term in type(exc).__name__.lower() for term in ("connect", "network")):
        return "Network connection error"
    return "Unclassified provider error"


def _response_text(response: object) -> str:
    """Return text content only, ignoring provider metadata and non-text blocks."""
    content = getattr(response, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
        return "\n".join(part for part in text_parts if part.strip()).strip()
    return ""


def main() -> int:
    prompt = input("Enter a test prompt: ").strip()
    if not prompt:
        print("Please enter a non-empty prompt.")
        return 1

    try:
        response = invoke_gemini(prompt)
        text = _response_text(response)
        print(f"\nYou: {prompt}\n")
        print("Sentinel AI:")
        print(text if text else "[No text response received.]")
        print("\n================================")
    except MissingAPIKeyError as exc:
        print(f"Configuration error: {exc}")
        return 1
    except Exception as exc:
        status = _status_code(exc)
        print(f"Gemini request failed ({_error_category(status, exc)}).")
        print(f"Exception class: {type(exc).__name__}")
        print(f"HTTP status code: {status if status is not None else 'unavailable'}")
        print(f"Provider error code: {_provider_code(exc)}")
        print(f"Description: {_safe_description(exc)}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
