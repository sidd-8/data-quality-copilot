from __future__ import annotations

from pathlib import Path

import pandas as pd

from dq_copilot.tools.base import Tool, ToolSpec


def read_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(Path(path))


def write_csv(path: str, records: list[dict]) -> str:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame.from_records(records).to_csv(output, index=False)
    return str(output)


read_csv_tool = Tool(
    ToolSpec(
        name="csv.read",
        description="Read a CSV file into a dataframe.",
        input_schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    ),
    read_csv,
)

write_csv_tool = Tool(
    ToolSpec(
        name="csv.write",
        description="Write records to a CSV file.",
        input_schema={
            "type": "object",
            "properties": {"path": {"type": "string"}, "records": {"type": "array"}},
            "required": ["path", "records"],
        },
    ),
    write_csv,
)

