from __future__ import annotations

from typing import Any

from dq_copilot.tools.base import Tool
from dq_copilot.tools.registry import default_tools


def to_langchain_tools(tools: dict[str, Tool] | None = None) -> list[Any]:
    try:
        from langchain.tools import StructuredTool
    except ImportError as exc:
        raise ImportError("Install the langchain extra: pip install -e '.[langchain]'") from exc

    return [
        StructuredTool.from_function(
            func=tool.func,
            name=tool.spec.name.replace(".", "_"),
            description=tool.spec.description,
        )
        for tool in (tools or default_tools()).values()
    ]
