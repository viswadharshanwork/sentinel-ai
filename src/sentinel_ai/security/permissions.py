"""Central permissions for Sentinel AI's currently available tools."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from sentinel_ai.tools.tool_registry import TOOL_REGISTRY


@dataclass(frozen=True)
class ToolPermission:
    allowed: bool
    scope: str


TOOL_PERMISSIONS: Mapping[str, ToolPermission] = MappingProxyType({
    name: ToolPermission(True, capability.permission_requirement)
    for name, capability in TOOL_REGISTRY.items()
    if name != "none"
})


def get_tool_permission(tool: str) -> ToolPermission | None:
    """Return the registered permission or None for an unknown tool."""
    return TOOL_PERMISSIONS.get(tool)
