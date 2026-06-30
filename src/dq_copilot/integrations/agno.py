from __future__ import annotations

from typing import Any

from dq_copilot.tools.registry import mcp_tool_descriptors


def to_agno_tool_manifest() -> list[dict[str, Any]]:
    return mcp_tool_descriptors()

