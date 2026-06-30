from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class Tool:
    def __init__(self, spec: ToolSpec, func: Callable[..., Any]) -> None:
        self.spec = spec
        self._func = func

    def __call__(self, **kwargs: Any) -> Any:
        return self._func(**kwargs)

    @property
    def func(self) -> Callable[..., Any]:
        return self._func

    def as_mcp_descriptor(self) -> dict[str, Any]:
        return {
            "name": self.spec.name,
            "description": self.spec.description,
            "inputSchema": self.spec.input_schema,
        }
