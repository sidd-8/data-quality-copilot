from __future__ import annotations

from dq_copilot.tools.alerts import alert_tools
from dq_copilot.tools.base import Tool
from dq_copilot.tools.csv_tool import read_csv_tool, write_csv_tool
from dq_copilot.tools.sql_tool import query_sql_tool
from dq_copilot.tools.storage_tool import storage_tools


def default_tools() -> dict[str, Tool]:
    tools = [read_csv_tool, write_csv_tool, query_sql_tool, *storage_tools(), *alert_tools()]
    return {tool.spec.name: tool for tool in tools}


def mcp_tool_descriptors() -> list[dict]:
    return [tool.as_mcp_descriptor() for tool in default_tools().values()]

