"""Failure classification and validation helpers for bounded replanning."""

from typing import Any

from sentinel_ai.planning.task_planner import TaskPlanError, parse_task_plan, replan_prompt

_NON_RECOVERABLE_STATES = frozenset({"BLOCKED", "CANCELLED"})


def analyze_failure(status: str, error: str) -> dict[str, Any]:
    """Classify failures without granting permission to bypass existing policies."""
    if status in _NON_RECOVERABLE_STATES:
        category, recoverable = "authorization_or_approval", False
    else:
        lowered = str(error).casefold()
        if any(term in lowered for term in ("authentication", "unauthorized", "permission denied", "invalid request", "http 400", "http 401", "http 403", "http 404")):
            category, recoverable = "authorization_or_approval", False
        elif "deadline" in lowered or "timed out" in lowered or "timeout" in lowered or any(f"http {code}" in lowered for code in (429, 500, 502, 503, 504)):
            category = "transient_or_deadline"
            recoverable = True
        elif "dependency" in lowered or "reference" in lowered:
            category = "dependency_resolution"
            recoverable = True
        elif "verification" in lowered or "match" in lowered or "returned no" in lowered:
            category = "verification_failure"
            recoverable = True
        else:
            category = "tool_or_generation_failure"
            recoverable = True
    return {
        "recoverable": recoverable,
        "failure_category": category,
        "recommended_strategy": "replan" if recoverable else "stop",
        "explanation": "Recovery remains bounded by the executor's existing replan and deadline limits.",
    }


def generate_recovery_plan(
    model_runner,
    objective: str,
    completed: list[dict],
    failed: dict,
    remaining: list[dict],
    capacity: int,
    completed_ids: set[str],
    records_by_id: dict[str, dict],
) -> list[dict]:
    """Ask Gemini for a replacement plan, then apply the normal strict validator."""
    prompt = replan_prompt(objective, completed, failed, remaining, capacity)
    raw = model_runner(prompt)
    tasks = parse_task_plan(raw, objective, set(records_by_id) | completed_ids)
    if len(tasks) + len(completed_ids) > capacity + len(completed_ids):
        raise TaskPlanError("Recovery plan exceeds the remaining task capacity.")
    objective_text = objective.casefold()
    for task in tasks:
        grounded_key = "filename" if task["tool"] == "file_creator" else "path" if task["tool"] == "file_reader" else None
        if grounded_key:
            value = task["arguments"].get(grounded_key)
            if not isinstance(value, str) or value.casefold() not in objective_text:
                raise TaskPlanError(f"Recovery plan introduced an unrequested workspace {grounded_key}.")
    return tasks
