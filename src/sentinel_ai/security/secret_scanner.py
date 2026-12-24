"""Detect and redact common credentials without reading environment files."""

import re
from typing import Any

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b(?:[A-Z0-9_]*(?:API[_-]?KEY|ACCESS[_-]?TOKEN|AUTH[_-]?TOKEN|SECRET|PASSWORD|CREDENTIAL)[A-Z0-9_]*)"
            r"\s*[:=]\s*(['\"]?)([^\s,;\"']{8,})\1"
        ),
    ),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
)


def scan_secrets(value: str) -> list[str]:
    """Return credential categories found in a string, never the matched values."""
    if not isinstance(value, str):
        return []
    return [category for category, pattern in _SECRET_PATTERNS if pattern.search(value)]


def redact_secrets(value: Any) -> Any:
    """Redact credentials recursively from strings, containers, and audit data."""
    if isinstance(value, str):
        redacted = value
        for category, pattern in _SECRET_PATTERNS:
            replacement = "[REDACTED_SECRET]"
            if category == "credential_assignment":
                redacted = pattern.sub(lambda match: f"{match.group(0).split(match.group(2))[0]}{replacement}", redacted)
            else:
                redacted = pattern.sub(replacement, redacted)
        return redacted
    if isinstance(value, dict):
        return {
            redact_secrets(key) if isinstance(key, str) else key: redact_secrets(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(item) for item in value)
    return value
