from __future__ import annotations

from pathlib import Path

import pandas as pd

from dq_copilot.tools.base import Tool, ToolSpec


def query_duckdb(query: str, database: str = ":memory:") -> pd.DataFrame:
    import duckdb

    Path(database).parent.mkdir(parents=True, exist_ok=True) if database != ":memory:" else None
    with duckdb.connect(database) as connection:
        return connection.execute(query).fetchdf()


def register_csv_and_query(path: str, query: str, table_name: str = "dataset") -> pd.DataFrame:
    import duckdb

    with duckdb.connect(":memory:") as connection:
        connection.execute(f"CREATE VIEW {table_name} AS SELECT * FROM read_csv_auto(?)", [path])
        return connection.execute(query).fetchdf()


query_sql_tool = Tool(
    ToolSpec(
        name="sql.query",
        description="Run a DuckDB SQL query. The interface can be backed by Postgres in deployment.",
        input_schema={
            "type": "object",
            "properties": {"query": {"type": "string"}, "database": {"type": "string"}},
            "required": ["query"],
        },
    ),
    query_duckdb,
)
