from __future__ import annotations

from typing import Any

import pandas as pd

from dq_copilot.core.models import ColumnProfile, DatasetProfile


def profile_dataframe(df: pd.DataFrame, sample_size: int = 5) -> DatasetProfile:
    columns: dict[str, ColumnProfile] = {}
    for name in df.columns:
        series = df[name]
        numeric = pd.api.types.is_numeric_dtype(series)
        columns[name] = ColumnProfile(
            dtype=str(series.dtype),
            null_count=int(series.isna().sum()),
            null_rate=float(series.isna().mean()) if len(series) else 0.0,
            distinct_count=int(series.nunique(dropna=True)),
            min=_safe_stat(series, "min"),
            max=_safe_stat(series, "max"),
            mean=float(series.mean()) if numeric and series.notna().any() else None,
        )

    sample_rows = _json_records(df.head(sample_size))
    return DatasetProfile(
        row_count=len(df),
        column_count=len(df.columns),
        columns=columns,
        sample_rows=sample_rows,
    )


def _safe_stat(series: pd.Series, stat: str) -> float | str | None:
    if series.dropna().empty:
        return None
    value = getattr(series, stat)()
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    return value


def _json_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    clean = df.astype(object).where(pd.notna(df), None)
    return clean.to_dict(orient="records")

