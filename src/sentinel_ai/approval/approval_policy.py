"""Default-deny policy for actions that need a human decision."""

APPROVAL_REQUIRED_TOOLS = frozenset({"file_creator"})
KNOWN_NO_APPROVAL_TOOLS = frozenset({"calculator", "file_reader", "web_search", "browser", "email_drafter"})


def requires_approval(tool: str) -> bool:
    """Unknown tools require approval unless explicitly listed as safe to proceed."""
    return tool not in KNOWN_NO_APPROVAL_TOOLS


def describe_action(tool: str, arguments: dict) -> str:
    if tool == "file_creator":
        return f"Create workspace file {arguments.get('filename', '[invalid filename]')}\nContent: {arguments.get('content', '')}"
    return f"Run tool {tool} with arguments: {arguments!r}"
