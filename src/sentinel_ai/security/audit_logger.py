"""Small structured security audit logger with recursive secret redaction."""

from typing import Any

from sentinel_ai.security.secret_scanner import redact_secrets


def log_security_event(event: str, **fields: Any) -> None:
    try:
        safe_fields = redact_secrets(fields)
        parts = [f"{key.replace('_', ' ').title()}: {value}" for key, value in safe_fields.items()]
        suffix = " | " + " | ".join(parts) if parts else ""
        print(f"[SECURITY] {event}{suffix}", flush=True)
        # Persist only the already-redacted, structured security decision metadata.
        normalized_event = str(event).casefold()
        if any(marker in normalized_event for marker in ("decision", "approval", "blocked", "failed", "rejected")):
            try:
                from sentinel_ai.monitoring.observability import emit_event
                emit_event("security", "security_event", status="RECORDED", details={"event": str(event)[:120], "fields": safe_fields})
            except Exception:
                pass
    except Exception:
        # Audit output failure must not leak data or override a fail-closed decision.
        return
