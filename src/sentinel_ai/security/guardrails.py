"""Independent permission, validation, and risk decisions for tool execution."""

from dataclasses import dataclass
from typing import Any, Literal

from sentinel_ai.security.audit_logger import log_security_event
from sentinel_ai.security.input_validator import (
    prompt_injection_reason,
    validate_tool_arguments,
    validate_user_request,
)
from sentinel_ai.security.permissions import get_tool_permission
from sentinel_ai.security.secret_scanner import redact_secrets, scan_secrets
from sentinel_ai.tools.tool_registry import TOOL_REGISTRY

RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    tool: str
    risk_level: RiskLevel
    reason: str


def evaluate_user_request(request: str) -> GuardrailDecision:
    """Reject unsafe or invalid ingress before any Gemini prompt is constructed."""
    log_security_event("Evaluating user request")
    try:
        reason = validate_user_request(request)
        if reason:
            log_security_event("Risk classification", risk_level="HIGH", reason=reason)
            log_security_event("Guardrail decision", decision="BLOCKED", reason=reason)
            return GuardrailDecision(False, "request", "HIGH", reason)
        log_security_event("Risk classification", risk_level="LOW", reason="Valid user request")
        log_security_event("Input validation", result="PASSED")
        return GuardrailDecision(True, "request", "LOW", "Request is valid.")
    except Exception:
        reason = "Security evaluation failed; request blocked by fail-closed policy."
        log_security_event("Guardrail decision", decision="BLOCKED", reason=reason)
        return GuardrailDecision(False, "request", "HIGH", reason)


def classify_risk(tool: str, arguments: dict[str, Any], request: str = "") -> RiskLevel:
    if prompt_injection_reason(request) or scan_secrets(request):
        return "HIGH"
    capability = TOOL_REGISTRY.get(tool)
    if capability is None or tool == "none":
        return "HIGH"
    return capability.risk_classification


def evaluate_tool_request(tool: str, arguments: Any, request: str = "") -> GuardrailDecision:
    """Fail-closed tool authorization independent of Gemini and planner output."""
    log_security_event("Evaluating tool request")
    log_security_event("Tool", tool=tool)
    try:
        risk = classify_risk(tool, arguments if isinstance(arguments, dict) else {}, request)
        log_security_event("Risk classification", risk_level=risk, reason="Tool and request classification")
        permission = get_tool_permission(tool)
        if permission is None or not permission.allowed:
            reason = "Unknown or unauthorized tool."
            log_security_event("Permission", permission="DENIED")
            log_security_event("Guardrail decision", decision="BLOCKED", reason=reason)
            return GuardrailDecision(False, tool, "HIGH", reason)
        log_security_event("Permission", permission="ALLOWED", scope=permission.scope)

        injection = prompt_injection_reason(request)
        if injection:
            reason = injection
            log_security_event("Input validation", result="FAILED", reason=reason)
            log_security_event("Guardrail decision", decision="BLOCKED", reason=reason)
            return GuardrailDecision(False, tool, "HIGH", reason)
        if scan_secrets(request):
            reason = "Request contains a credential-like value; sensitive input was blocked."
            log_security_event("Input validation", result="FAILED", reason=reason)
            log_security_event("Guardrail decision", decision="BLOCKED", reason=reason)
            return GuardrailDecision(False, tool, "HIGH", reason)
        validation_error = validate_tool_arguments(tool, arguments)
        if validation_error:
            elevated = "path" in validation_error.lower() or "traversal" in validation_error.lower()
            if elevated:
                risk = "HIGH"
                log_security_event("Risk classification", risk_level=risk, reason=validation_error)
            log_security_event("Input validation", result="FAILED", reason=validation_error)
            log_security_event("Guardrail decision", decision="BLOCKED", reason=validation_error)
            return GuardrailDecision(False, tool, risk, validation_error)
        argument_injection = prompt_injection_reason(str(arguments))
        if argument_injection:
            log_security_event("Input validation", result="FAILED", reason=argument_injection)
            log_security_event("Guardrail decision", decision="BLOCKED", reason=argument_injection)
            return GuardrailDecision(False, tool, "HIGH", argument_injection)
        if scan_secrets(str(arguments)):
            reason = "Tool arguments contain a credential-like value."
            log_security_event("Input validation", result="FAILED", reason=reason)
            log_security_event("Guardrail decision", decision="BLOCKED", reason=reason)
            return GuardrailDecision(False, tool, "HIGH", reason)

        log_security_event("Input validation", result="PASSED")
        log_security_event("Guardrail decision", decision="APPROVED")
        return GuardrailDecision(True, tool, risk, "Request is permitted and valid.")
    except Exception:
        reason = "Security evaluation failed; request blocked by fail-closed policy."
        log_security_event("Guardrail decision", decision="BLOCKED", reason=reason)
        return GuardrailDecision(False, tool, "HIGH", reason)


def inspect_untrusted_content(content: Any) -> tuple[Any, bool]:
    """Redact secrets and flag instruction-like content while retaining trust boundaries."""
    redacted = redact_secrets(content)
    text = redacted if isinstance(redacted, str) else str(redacted)
    return redacted, prompt_injection_reason(text) is not None
