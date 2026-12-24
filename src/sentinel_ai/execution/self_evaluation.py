"""Deterministic task evaluation and non-authorizing execution reflection."""

from typing import Any, Callable, TypedDict



class TaskEvaluation(TypedDict):
    success: bool
    quality_score: float
    problems: list[str]
    explanation: str
    recommended_next_action: str


class TaskReflection(TypedDict):
    tool_appropriate: bool
    arguments_were_resolved: bool
    dependencies_satisfied: bool
    objective_evidence: str
    improvement: str
    may_authorize_execution: bool


def evaluate_task(
    task: dict[str, Any],
    arguments: dict[str, Any],
    tool_success: bool,
    data: Any,
    verifier: Callable | None = None,
) -> TaskEvaluation:
    """Use deterministic tool postconditions to assess a task result."""
    if verifier is None:
        from sentinel_ai.execution.task_executor import verify_task_result
        verifier = verify_task_result
    verified, explanation = verifier(task, arguments, tool_success, data)
    problems: list[str] = []
    if not tool_success:
        problems.append("Tool execution did not report success.")
    elif not verified:
        problems.append(explanation or "The result did not satisfy its deterministic postcondition.")
    if task.get("tool") in {"none", "email_drafter", "file_reader"} and (not isinstance(data, str) or not data.strip()):
        if "The task returned empty or incomplete text." not in problems:
            problems.append("The task returned empty or incomplete text.")
    success = bool(tool_success and verified and not problems)
    return {
        "success": success,
        "quality_score": 1.0 if success else 0.0,
        "problems": problems,
        "explanation": explanation,
        "recommended_next_action": "continue" if success else "replan",
    }


def reflect_on_result(
    task: dict[str, Any],
    evaluation: TaskEvaluation,
    dependencies_satisfied: bool,
    arguments_were_resolved: bool = True,
) -> TaskReflection:
    """Record a deterministic reflection; it never grants execution authority."""
    tool = task.get("tool", "")
    allowed = {"calculator", "file_reader", "file_creator", "web_search", "browser", "email_drafter", "none"}
    description = str(task.get("description", "")).casefold()
    intent_terms = {
        "calculator": {"calculate", "calculation", "arithmetic", "numeric", "sum", "multiply", "divide"},
        "file_reader": {"read", "open", "load", "inspect", "review file"},
        "file_creator": {"create", "write", "save", "store file"},
        "web_search": {"search", "research", "latest", "current information", "look up"},
        "browser": {"open", "visit", "read webpage", "page content", "website"},
        "email_drafter": {"email", "draft message"},
        "none": {"generate", "summarize", "format", "draft text", "compose", "explain", "answer", "write text"},
    }
    selected_is_explicitly_relevant = tool in intent_terms and any(term in description for term in intent_terms[tool])
    other_tool_is_explicitly_relevant = any(
        candidate != tool and any(term in description for term in terms)
        for candidate, terms in intent_terms.items()
    )
    appropriate = tool in allowed and (selected_is_explicitly_relevant or not other_tool_is_explicitly_relevant)
    issues = []
    if not appropriate:
        issues.append("The selected tool appears mismatched with the task description or is outside the validated tool set.")
    if not arguments_were_resolved:
        issues.append("Task arguments were not fully resolved before execution.")
    if not dependencies_satisfied:
        issues.append("A required dependency was not completed.")
    if evaluation["problems"]:
        issues.extend(evaluation["problems"])
        issues.append("A separately validated recovery plan may improve the result.")
    else:
        issues.append("No alternative approach is indicated by the verified result.")
    return {
        "tool_appropriate": appropriate,
        "arguments_were_resolved": arguments_were_resolved,
        "dependencies_satisfied": dependencies_satisfied,
        "objective_evidence": evaluation["explanation"],
        "improvement": "; ".join(issues) if issues else "No deterministic execution issue was detected.",
        "may_authorize_execution": False,
    }
