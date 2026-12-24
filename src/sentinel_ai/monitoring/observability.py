"""Persisted observability events, metrics, health checks, and safe reports."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from typing import Any

from sentinel_ai.memory.memory_store import MemoryStore, MemoryStoreError
from sentinel_ai.security.secret_scanner import redact_secrets
from sentinel_ai.config import ConfigurationError, load_settings
from sentinel_ai.runtime.health import check_workspace


def categorize_error(error: Any, *, status: Any = None, category: str | None = None) -> str:
    """Return a stable diagnostic category without retaining the exception text."""
    if category in {"security", "approval", "database", "configuration", "tool", "provider", "network", "timeout", "recovery"}:
        return category
    text = str(error or "").casefold()
    status_text = str(status or "")
    if isinstance(error, TimeoutError) or "timeout" in text or "timed out" in text or "deadline" in text:
        return "timeout"
    if status_text in {"401", "403"} or any(term in text for term in ("unauthorized", "permission denied", "authentication")):
        return "configuration"
    if status_text == "429" or "quota" in text or "rate limit" in text:
        return "provider"
    if status_text in {"500", "502", "503", "504"} or "provider" in text or "api error" in text:
        return "provider"
    if any(term in text for term in ("dns", "network", "connection", "socket")):
        return "network"
    if "sqlite" in text or "database" in text:
        return "database"
    return "tool" if error else "unknown"


def emit_event(category: str, event: str, *, store=None, execution_id: str | None = None, task_id: str | None = None, status: str | None = None, duration_ms: int | None = None, retry_count: int | None = None, error: Any = None, error_category: str | None = None, details: dict | None = None) -> bool:
    """Best-effort event sink; observability failures never authorize or block tools."""
    try:
        selected_store = store or MemoryStore()
        safe_details = redact_secrets(details or {})
        if error is not None:
            safe_details = {**safe_details, "exception_class": type(error).__name__ if isinstance(error, BaseException) else "ReportedError"}
            error_category = error_category or categorize_error(error)
        selected_store.record_observability_event(category, event, execution_id=execution_id, task_id=task_id, status=status, duration_ms=duration_ms, retry_count=retry_count, error_category=error_category, details=safe_details)
        return True
    except Exception:
        return False


def system_health(store=None) -> dict[str, Any]:
    store = store or MemoryStore()
    checks: dict[str, dict[str, Any]] = {}
    try:
        settings = load_settings()
        checks["configuration"] = {"status": "ok", "credential_value_exposed": False}
    except ConfigurationError as exc:
        settings = None
        checks["configuration"] = {"status": "invalid", "error": str(exc), "credential_value_exposed": False}
    try:
        with store._connect() as connection:
            integrity = connection.execute("PRAGMA quick_check").fetchone()[0]
            versions = [row[0] for row in connection.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        checks["sqlite"] = {"status": "ok" if integrity == "ok" else "degraded", "integrity_check": integrity}
        checks["schema"] = {"status": "ok" if 3 in versions and {"task_runs", "execution_tasks", "observability_events", "conversation_summaries", "memory_conflicts"} <= tables else "degraded", "versions": versions}
    except Exception as exc:
        checks["sqlite"] = {"status": "unavailable", "error_category": categorize_error(exc)}
        checks["schema"] = {"status": "unavailable", "error_category": "database"}
    try:
        from sentinel_ai.tools.tool_registry import TOOL_REGISTRY
        checks["tool_registry"] = {"status": "ok" if TOOL_REGISTRY else "degraded", "registered_capabilities": len(TOOL_REGISTRY)}
    except Exception as exc:
        checks["tool_registry"] = {"status": "unavailable", "error_category": categorize_error(exc)}
    try:
        from sentinel_ai.llm_config import _load_project_env
        _load_project_env()
        settings = load_settings(load_env=False)
        checks["model_configuration"] = {
            "status": "configured" if settings.model_api_key_configured else "not_configured",
            "provider": settings.model_provider,
            "model": settings.model if settings.model_provider == "gemini" else settings.openai_model,
            "credential_configured": settings.model_api_key_configured,
            "fallback_provider": settings.fallback_provider,
            "fallback_credential_configured": settings.fallback_api_key_configured,
            "credential_value_exposed": False,
            "external_connectivity": "not_checked",
        }
    except Exception as exc:
        checks["model_configuration"] = {"status": "unavailable", "credential_value_exposed": False, "error_category": categorize_error(exc)}
    root = getattr(store, "workspace", None)
    workspace_report = check_workspace(root) if root else {"ok": False, "status": "unavailable"}
    checks["workspace"] = {"status": "ok" if workspace_report["ok"] else "unavailable", "temporary_probe_cleaned": workspace_report.get("temporary_probe_cleaned", False), "incomplete_operations_remaining": workspace_report.get("incomplete_operations_remaining", 0)}
    try:
        store.list_memories()
        integrity = store.check_integrity()
        checks["memory"] = {"status": "ok" if integrity["ok"] else "degraded"}
    except Exception as exc:
        checks["memory"] = {"status": "unavailable", "error_category": categorize_error(exc)}
    checks["execution_recovery"] = {"status": "ok" if checks["schema"]["status"] == "ok" else "degraded", "eligible_unfinished": _unfinished_count(store)}
    checks["external_provider_connectivity"] = {"status": "not_checked", "detail": "Health checks do not make provider API requests."}
    return {"overall": "ok" if all(item["status"] in {"ok", "configured", "not_configured", "not_checked"} for item in checks.values()) else "degraded", "checks": checks}


def _unfinished_count(store) -> int:
    try:
        return sum(run["status"] in {"PENDING", "RUNNING", "PAUSED"} for run in store.recent_task_runs(100))
    except Exception:
        return -1


def render_command(command: str, store=None) -> str:
    """Render monitoring commands exclusively from persisted state and local checks."""
    store = store or MemoryStore()
    command = " ".join(command.strip().casefold().split())
    if command == "system health":
        data = system_health(store)
        lines = [f"System health: {data['overall']}"]
        lines.extend(f"- {name}: {item['status']}" for name, item in data["checks"].items())
        return "\n".join(lines)
    if command == "system statistics":
        stats = store.monitoring_snapshot()
        execs = stats["executions"]
        tasks = stats["tasks"]
        return (f"Executions: {execs['total']} total, {execs['successful']} successful, {execs['failed']} failed, {execs['cancelled']} cancelled.\n"
                f"Average duration: {execs['average_duration_seconds']} seconds. Tasks: {tasks['total']}, completion rate {tasks['completion_rate']:.1%}.\n"
                f"Retries: {stats['retry_count']}; timeouts: {stats['timeout_count']}.")
    if command == "execution history":
        runs = store.recent_task_runs(20)
        return "Execution history:\n" + "\n".join(f"- {run['id']}: {run['status']} — {redact_secrets(run['objective'])}" for run in runs) if runs else "No persisted executions were found."
    if command == "agent performance":
        agents = store.monitoring_snapshot()["agents"]
        if not agents:
            return "No persisted specialist performance data is available."
        return "Agent performance (completion is operational status, not an accuracy score):\n" + "\n".join(f"- {name}: {item['completed']}/{item['total']} completed; {item['failed']} failed; {item['retry_count']} retries; durations {item['duration_seconds']} seconds" for name, item in sorted(agents.items()))
    if command == "tool statistics":
        tools = store.monitoring_snapshot()["tools"]
        return "Tool executions:\n" + "\n".join(f"- {name}: {count}" for name, count in sorted(tools.items())) if tools else "No persisted tool execution events were found."
    if command == "recent errors":
        errors = store.observability_events(20, errors_only=True)
        return "Recent errors:\n" + "\n".join(f"- {event['timestamp']} [{event['error_category'] or event['category']}] {event['event']} status={event['status'] or 'unknown'}" for event in errors) if errors else "No persisted error events were found."
    if command == "system diagnostics":
        health = system_health(store)
        chain = store.verify_observability_chain()
        errors = store.observability_events(100, errors_only=True)
        return f"Diagnostics: health={health['overall']}; event_chain={'valid' if chain['valid'] else 'invalid'} ({chain['checked_events']} events); recent_errors={len(errors)}; provider_connectivity=not_checked."
    return "Unknown monitoring command."


MONITORING_COMMANDS = ("system health", "system statistics", "execution history", "agent performance", "tool statistics", "recent errors", "system diagnostics")
