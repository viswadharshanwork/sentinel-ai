"""Central capability descriptions used by planning and argument preflight."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping


@dataclass(frozen=True)
class ToolCapability:
    name: str
    description: str
    supported_operations: tuple[str, ...]
    required_arguments: tuple[str, ...]
    optional_arguments: tuple[str, ...]
    input_schema: Mapping[str, Any]
    permission_requirement: str
    risk_classification: str


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value):
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _capability(name, description, operations, required, optional, schema, permission, risk):
    return ToolCapability(
        name, description, tuple(operations), tuple(required), tuple(optional),
        _freeze(schema), permission, risk,
    )


TOOL_REGISTRY: Mapping[str, ToolCapability] = MappingProxyType({
    "calculator": _capability(
        "calculator", "Evaluate basic arithmetic without executing code.",
        ("calculate arithmetic expressions",), ("expression",), (),
        {"type": "object", "properties": {"expression": {"type": "string", "minLength": 1}}, "required": ["expression"], "additionalProperties": False},
        "Arithmetic expressions only", "LOW",
    ),
    "file_reader": _capability(
        "file_reader", "Read UTF-8 text files within the Sentinel workspace.",
        ("read a workspace text file",), ("path",), (),
        {"type": "object", "properties": {"path": {"type": "string", "minLength": 1}}, "required": ["path"], "additionalProperties": False},
        "Text files within the Sentinel workspace", "LOW",
    ),
    "file_creator": _capability(
        "file_creator", "Create a new UTF-8 text file in the Sentinel workspace; never overwrite.",
        ("create a new workspace text file",), ("filename", "content"), (),
        {"type": "object", "properties": {"filename": {"type": "string", "minLength": 1}, "content": {"type": "string"}}, "required": ["filename", "content"], "additionalProperties": False},
        "New text files within the Sentinel workspace; human approval required", "MEDIUM",
    ),
    "web_search": _capability(
        "web_search", "Search current web sources through the configured LangSearch integration.",
        ("search the web",), ("query",), ("count",),
        {"type": "object", "properties": {"query": {"type": "string", "minLength": 1}, "count": {"type": "integer", "minimum": 1, "maximum": 50}}, "required": ["query"], "additionalProperties": False},
        "Read-only web search", "LOW",
    ),
    "browser": _capability(
        "browser", "Open public webpages read-only and extract title, readable text, links, and metadata.",
        ("open or read public webpages", "extract titles, content, links, and metadata", "compare multiple public pages", "open result URLs from an already-selected web search task"), (), ("url", "urls", "search_results"),
        {"type": "object", "properties": {"url": {"type": "string", "format": "uri"}, "urls": {"type": "array", "items": {"type": "string", "format": "uri"}, "minItems": 1, "maxItems": 5}, "search_results": {"type": "object", "description": "Structured output from a declared web_search dependency"}}, "oneOf": [{"required": ["url"]}, {"required": ["urls"]}, {"required": ["search_results"]}], "additionalProperties": False},
        "Read-only public webpage navigation; local/private destinations blocked; no form submission, login, downloads, or uploads", "LOW",
    ),
    "email_drafter": _capability(
        "email_drafter", "Draft email text only. Does not send or connect to an account.",
        ("draft an email",), ("instructions",), ("subject",),
        {"type": "object", "properties": {"instructions": {"type": "string", "minLength": 1}, "subject": {"type": "string"}}, "required": ["instructions"], "additionalProperties": False},
        "Draft text only; no sending or account access", "MEDIUM",
    ),
    "none": _capability(
        "none", "Generate or transform text without access to external tools.",
        ("answer, summarize, or format text",), (), (),
        {"type": "object", "additionalProperties": True},
        "No external tool capability.", "LOW",
    ),
})


def registry_prompt_data() -> list[dict[str, Any]]:
    """Return JSON-friendly capability entries for the untrusted planning prompt."""
    return [
        {
            "name": item.name,
            "description": item.description,
            "supported_operations": list(item.supported_operations),
            "required_arguments": list(item.required_arguments),
            "optional_arguments": list(item.optional_arguments),
            "input_schema": _plain(item.input_schema),
            "permission_requirement": item.permission_requirement,
            "risk_classification": item.risk_classification,
        }
        for item in TOOL_REGISTRY.values()
    ]


def validate_capability_arguments(tool: str, arguments: Any) -> tuple[str | None, str | None]:
    """Return (missing_argument, malformed_reason) using the centralized schema."""
    capability = TOOL_REGISTRY.get(tool)
    if capability is None:
        return None, "Unknown tool capability."
    if not isinstance(arguments, dict):
        return None, "Tool arguments must be a JSON object."
    if tool == "none":
        return None, None
    properties = capability.input_schema.get("properties", {})
    unexpected = set(arguments) - set(properties)
    if unexpected:
        return None, "Tool arguments contain unsupported fields."
    if tool == "browser":
        modes = [key for key in ("url", "urls", "search_results") if key in arguments]
        if not modes:
            return "url, urls, or search_results", None
        if len(modes) > 1:
            return None, "Provide only one of url, urls, or search_results."
        mode = modes[0]
        if mode == "search_results" and isinstance(arguments[mode], dict) and set(arguments[mode]) == {"$ref"} and isinstance(arguments[mode]["$ref"], str):
            return None, None
        if mode == "search_results":
            value = arguments[mode]
            if not isinstance(value, dict) or value.get("available") is not True or not isinstance(value.get("results"), list):
                return None, "Browser search_results must be output from a successful web search."
            return None, None
        if mode == "url" and (not isinstance(arguments["url"], str) or not arguments["url"].strip()):
            return None, "Browser url must be a non-empty string."
        if mode == "urls" and (not isinstance(arguments["urls"], list) or not arguments["urls"] or len(arguments["urls"]) > 5 or not all(isinstance(item, str) and item.strip() for item in arguments["urls"])):
            return None, "Browser urls must contain between 1 and 5 non-empty URL strings."
        return None, None
    for key in capability.required_arguments:
        if key not in arguments or arguments[key] is None or arguments[key] == "":
            return key, None
    for key, value in arguments.items():
        if isinstance(value, dict) and set(value) == {"$ref"} and isinstance(value["$ref"], str):
            continue
        expected_type = properties[key].get("type")
        if expected_type == "string" and not isinstance(value, str):
            return None, f"Argument '{key}' must be text."
        if expected_type == "integer" and (isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 50):
            return None, "Search result count must be an integer from 1 to 50."
        if expected_type == "string" and isinstance(value, str) and len(value) > 20_000:
            return None, f"Argument '{key}' exceeds the supported length."
    return None, None
