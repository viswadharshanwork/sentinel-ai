"""Parse and validate Gemini's structured task plans before any execution."""

import json
import re
from typing import Any, TypedDict

from sentinel_ai.config import load_settings
from sentinel_ai.tools.tool_registry import TOOL_REGISTRY, registry_prompt_data, validate_capability_arguments

MAX_TASKS_PER_PLAN = load_settings().max_tasks_per_plan
ALLOWED_TASK_TOOLS = frozenset(TOOL_REGISTRY)
_TEXT_REFERENCE = re.compile(r"\$ref:([A-Za-z0-9_-]+)\.output|\$\{([A-Za-z0-9_-]+)\.output\}")


def _reference_ids(value: Any) -> list[str]:
    if isinstance(value, dict):
        if "$ref" in value:
            if set(value) != {"$ref"} or not isinstance(value["$ref"], str):
                raise TaskPlanError("Task output reference must be a single $ref field.")
            match = re.fullmatch(r"([A-Za-z0-9_-]+)\.output", value["$ref"])
            if not match:
                raise TaskPlanError("Task output reference has invalid syntax.")
            return [match.group(1)]
        return [task_id for item in value.values() for task_id in _reference_ids(item)]
    if isinstance(value, list):
        return [task_id for item in value for task_id in _reference_ids(item)]
    if isinstance(value, str):
        matches = list(_TEXT_REFERENCE.finditer(value))
        remainder = _TEXT_REFERENCE.sub("", value)
        if "$ref" in remainder or "${" in remainder:
            raise TaskPlanError("Task output reference has invalid syntax.")
        return [match.group(1) or match.group(2) for match in matches]
    return []


class TaskPlanError(ValueError):
    """A plan has unsupported structure, tools, limits, or dependencies."""


class TaskSpec(TypedDict):
    id: str
    description: str
    tool: str
    arguments: dict[str, Any]
    dependencies: list[str]
    critical: bool
    expected_result: Any


def validate_task_plan(objective: str, tasks: Any, completed_ids: set[str] | None = None) -> list[TaskSpec]:
    if not isinstance(objective, str) or not objective.strip():
        raise TaskPlanError("Task objective must be a non-empty string.")
    if not isinstance(tasks, list) or not tasks:
        raise TaskPlanError("Plan must contain at least one task.")
    if len(tasks) > MAX_TASKS_PER_PLAN:
        raise TaskPlanError(f"Plan exceeds the maximum of {MAX_TASKS_PER_PLAN} tasks.")
    known = set(completed_ids or ())
    validated: list[TaskSpec] = []
    for raw in tasks:
        if not isinstance(raw, dict):
            raise TaskPlanError("Each task must be a JSON object.")
        task_id = raw.get("id")
        description = raw.get("description")
        tool = raw.get("tool", "none")
        arguments = raw.get("arguments", {})
        dependencies = raw.get("dependencies", [])
        critical = raw.get("critical", True)
        if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", task_id) or task_id in known:
            raise TaskPlanError("Task IDs must be unique short identifiers.")
        if not isinstance(description, str) or not description.strip() or len(description) > 500:
            raise TaskPlanError(f"Task {task_id} requires a concise description.")
        if not isinstance(tool, str) or tool not in ALLOWED_TASK_TOOLS:
            raise TaskPlanError(f"Task {task_id} selected an unsupported tool.")
        if not isinstance(arguments, dict) or not isinstance(dependencies, list) or not all(isinstance(item, str) for item in dependencies):
            raise TaskPlanError(f"Task {task_id} has invalid arguments or dependencies.")
        if type(critical) is not bool or task_id in dependencies:
            raise TaskPlanError(f"Task {task_id} has invalid critical/dependency fields.")
        unresolved = set(dependencies) - known
        if unresolved:
            raise TaskPlanError(f"Task {task_id} depends on a missing or later task.")
        refs = _reference_ids(arguments)
        if "expected_result" in raw:
            refs.extend(_reference_ids(raw["expected_result"]))
        if any(reference not in dependencies for reference in refs):
            raise TaskPlanError(f"Task {task_id} references output that is not a declared dependency.")
        missing_argument, malformed_reason = validate_capability_arguments(tool, arguments)
        if missing_argument:
            raise TaskPlanError(f"Task {task_id} is missing required argument '{missing_argument}'.")
        if malformed_reason:
            raise TaskPlanError(f"Task {task_id} has invalid arguments: {malformed_reason}")
        spec: TaskSpec = {"id": task_id, "description": description.strip(), "tool": tool, "arguments": arguments, "dependencies": dependencies, "critical": critical}
        if "expected_result" in raw:
            spec["expected_result"] = raw["expected_result"]
        validated.append(spec)
        known.add(task_id)
    return validated


def parse_task_plan(raw: str, objective: str, completed_ids: set[str] | None = None) -> list[TaskSpec]:
    candidate = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", candidate, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
    try:
        value = json.loads(candidate)
    except (TypeError, json.JSONDecodeError) as exc:
        raise TaskPlanError("Planner did not return valid JSON.") from exc
    if not isinstance(value, dict) or "tasks" not in value:
        raise TaskPlanError("Planner response must contain a tasks array.")
    return validate_task_plan(objective, value["tasks"], completed_ids)


def replan_prompt(objective: str, completed: list[dict], failed: dict, remaining: list[dict], capacity: int) -> str:
    return (
        "Create a replacement JSON plan for only the incomplete work. Return {\"tasks\":[...]} with each task having "
        "id, description, tool, arguments, dependencies, critical. Use this capability registry as the source of tools and schemas: "
        f"{json.dumps(registry_prompt_data(), ensure_ascii=False)}. Never request sending email, deletion, or shell execution. Completed work "
        "must not be repeated. Use completed task IDs only when needed as dependencies. Do not exceed the stated task limit.\n"
        f"Objective: {json.dumps(objective)}\nCompleted: {json.dumps(completed, ensure_ascii=False)}\n"
        f"Failed task: {json.dumps(failed, ensure_ascii=False)}\nRemaining: {json.dumps(remaining, ensure_ascii=False)}\n"
        f"Maximum tasks in replacement plan: {capacity}"
    )
