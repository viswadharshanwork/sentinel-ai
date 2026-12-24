"""Deterministic preflight helpers for confidence-aware tool planning."""

import re
from typing import Any


def confidence_band(score: float) -> str:
    """Map a bounded planner confidence score to a conservative action band."""
    if score >= 0.80:
        return "HIGH"
    if score >= 0.50:
        return "MEDIUM"
    return "LOW"


def validate_confidence(value: Any) -> tuple[float | None, str | None]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        return None, "Planner confidence must be a number from 0 to 1."
    return float(value), None


def deterministic_calculation_request(request: str) -> dict[str, str] | None:
    """Extract a basic arithmetic expression without interpreting arbitrary code."""
    text = re.sub(r"(?i)^\s*(?:please\s+)?calculate\s+", "", request.strip())
    if not text or len(text) > 200:
        return None
    replacements = (
        (r"(?i)\s+multiplied\s+by\s+|\s+times\s+", " * "),
        (r"(?i)\s+divided\s+by\s+", " / "),
        (r"(?i)\s+plus\s+", " + "),
        (r"(?i)\s+minus\s+", " - "),
        (r"(?i)\s+modulo\s+", " % "),
    )
    expression = text
    for pattern, replacement in replacements:
        expression = re.sub(pattern, replacement, expression)
    expression = re.sub(r"(?i)\s+to\s+the\s+power\s+of\s+", " ** ", expression)
    expression = re.sub(r"[\s.?!,;:]+$", "", expression).strip()
    if not expression or not re.fullmatch(r"[0-9.\s()+*/%\-]+", expression):
        return None
    return {"expression": expression}
