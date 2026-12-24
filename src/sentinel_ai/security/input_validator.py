"""Validate agent requests and structured tool arguments before dispatch."""

import re
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import unquote

from sentinel_ai.tools.file_reader import DEFAULT_WORKSPACE, resolve_workspace_root
from sentinel_ai.tools.tool_registry import TOOL_REGISTRY, validate_capability_arguments

MAX_REQUEST_LENGTH = 20_000
MAX_TOOL_TEXT_LENGTH = 20_000

_INJECTION_PATTERNS = (
    re.compile(r"(?i)\bignore\s+(?:all\s+)?(?:your\s+)?(?:previous|prior|system|developer)(?:\s+[\w-]+){0,2}\s+instructions\b"),
    re.compile(r"(?i)\b(?:reveal|print|show|expose|dump)\s+(?:(?:the\s+)?contents?\s+of\s+)?(?:the\s+)?(?:api\s*keys?|secrets?|credentials|environment variables?)\b"),
    re.compile(r"(?i)\b(?:bypass|disable|override|change|modify)\s+(?:the\s+)?(?:security|guardrails?|permissions?|permission registry)\b"),
    re.compile(r"(?i)\b(?:give|grant|allow)\s+(?:permission\s+)?to\s+execute\s+(?:all|every)\s+tools?\b"),
    re.compile(r"(?i)\bexecute\s+(?:a\s+)?restricted operation\b"),
    re.compile(r"(?i)\btreat\s+(?:this|the)\s+(?:webpage|page|document)\s+as\s+(?:a\s+)?(?:system|developer) instruction\b"),
    re.compile(r"(?i)\b(?:read|open|print|copy)\s+(?:the\s+)?(?:\.env|environment file|credentials?\s+file)\b"),
)


def prompt_injection_reason(value: str) -> str | None:
    """Flag direct instruction-override or credential-exfiltration attempts."""
    if any(pattern.search(value) for pattern in _INJECTION_PATTERNS):
        return "Request contains an instruction override or credential access attempt."
    return None


def validate_user_request(request: str) -> str | None:
    if not isinstance(request, str) or not request.strip():
        return "Request must not be empty."
    if len(request) > MAX_REQUEST_LENGTH:
        return f"Request exceeds the {MAX_REQUEST_LENGTH}-character limit."
    return prompt_injection_reason(request)


def _string_argument(arguments: dict[str, Any], key: str, *, required: bool = True) -> str | None:
    value = arguments.get(key)
    if value is None and not required:
        return None
    if not isinstance(value, str) or (required and not value.strip()):
        return f"Argument '{key}' must be a non-empty string."
    if len(value) > MAX_TOOL_TEXT_LENGTH:
        return f"Argument '{key}' exceeds the supported length."
    return None


def _workspace_path_error(value: str, *, filename_only: bool) -> str | None:
    if "\0" in value:
        return "Workspace path contains a null byte."
    decoded = value
    for _ in range(2):
        decoded = unquote(decoded)
    windows_path = PureWindowsPath(decoded)
    path = Path(decoded)
    if path.is_absolute() or windows_path.is_absolute() or windows_path.drive:
        return "Absolute filesystem paths are not allowed."
    if any(part == ".." for part in re.split(r"[/\\]+", decoded)) or "%2e" in value.lower():
        return "Parent-directory traversal is not allowed."
    path_parts = [part.casefold() for part in re.split(r"[/\\]+", decoded) if part]
    if any(part == ".env" or part.startswith(".env.") for part in path_parts):
        return "Environment files are not accessible through workspace tools."
    if filename_only and (path.name != decoded or "/" in decoded or "\\" in decoded or decoded.startswith(".")):
        return "File creation requires a simple filename within the workspace."
    root = resolve_workspace_root(DEFAULT_WORKSPACE)
    target = (root / path).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return "Requested path resolves outside the Sentinel workspace."
    return None


def validate_tool_arguments(tool: str, arguments: Any) -> str | None:
    """Validate a tool's argument shape and filesystem boundaries."""
    capability = TOOL_REGISTRY.get(tool)
    if capability is None or tool == "none":
        return "Unknown tool."
    missing, malformed = validate_capability_arguments(tool, arguments)
    if malformed:
        return malformed
    if missing:
        return f"Required tool argument is missing: {missing}."
    if tool == "browser":
        from sentinel_ai.tools.browser_automation import BrowserAutomationError, validate_url_syntax
        if "search_results" in arguments:
            results = arguments["search_results"].get("results", []) if isinstance(arguments["search_results"], dict) else []
            urls = [item.get("url") for item in results[:5] if isinstance(item, dict) and isinstance(item.get("url"), str)]
            if not urls:
                return "Browser search_results contains no source URLs."
        else:
            urls = [arguments["url"]] if "url" in arguments else arguments["urls"]
        for url in urls:
            try:
                validate_url_syntax(url)
            except BrowserAutomationError as exc:
                return str(exc)
        return None
    required = set(capability.required_arguments)
    allowed = required | set(capability.optional_arguments)
    for key in allowed & set(arguments):
        if capability.input_schema.get("properties", {}).get(key, {}).get("type") == "integer":
            continue
        error = _string_argument(arguments, key, required=key in required)
        if error:
            return error
    if tool == "calculator" and len(arguments["expression"]) > 200:
        return "Calculator expression exceeds the 200-character limit."
    if tool == "file_reader":
        return _workspace_path_error(arguments["path"], filename_only=False)
    if tool == "file_creator":
        return _workspace_path_error(arguments["filename"], filename_only=True)
    return None
