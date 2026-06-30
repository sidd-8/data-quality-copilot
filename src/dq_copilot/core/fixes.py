from __future__ import annotations

from typing import Any

import pandas as pd

from dq_copilot.core.models import Anomaly, FixAction, FixProposal, RootCause


def explain_root_causes(anomalies: list[Anomaly]) -> list[RootCause]:
    causes: list[RootCause] = []
    for anomaly in anomalies:
        rule = anomaly.evidence.get("rule")
        if rule == "not_null":
            cause = "Missing upstream value"
            rationale = "The field is empty where validation requires a value."
            confidence = 0.82
        elif rule == "non_negative":
            cause = "Sign or refund encoding error"
            rationale = "A metric expected to be non-negative arrived below zero."
            confidence = 0.76
        elif rule == "allowed_values":
            cause = "Enum drift"
            rationale = "The value does not match the known category vocabulary."
            confidence = 0.74
        elif anomaly.kind == "ml_outlier":
            cause = "Distribution shift or extreme transaction"
            rationale = "The row is far from learned numeric patterns for this batch."
            confidence = 0.68
        else:
            cause = "Schema or rule mismatch"
            rationale = "The issue is tied to a configured data quality rule."
            confidence = 0.6

        causes.append(
            RootCause(
                anomaly_id=anomaly.anomaly_id,
                cause=cause,
                confidence=confidence,
                rationale=rationale,
            )
        )
    return causes


def propose_fixes(df: pd.DataFrame, anomalies: list[Anomaly]) -> list[FixProposal]:
    proposals: list[FixProposal] = []
    for anomaly in anomalies:
        rule = anomaly.evidence.get("rule")
        current = _current_value(df, anomaly.row_index, anomaly.column)

        if rule == "not_null" and anomaly.column:
            proposed = _impute_value(df[anomaly.column])
            action = FixAction.IMPUTE
            rationale = f"Impute '{anomaly.column}' with the column median/mode."
        elif rule == "non_negative" and anomaly.column:
            proposed = abs(float(current)) if current is not None else 0
            action = FixAction.CLAMP
            rationale = "Convert a negative value to its absolute value for human review."
        elif rule == "allowed_values" and anomaly.column:
            proposed = _mode(df[anomaly.column])
            action = FixAction.MAP_VALUE
            rationale = "Map unexpected category to the most common known value."
        elif anomaly.kind == "ml_outlier":
            proposed = None
            action = FixAction.NO_OP
            rationale = "Flag for review; no automatic correction is safe for this outlier."
        else:
            proposed = None
            action = FixAction.NO_OP
            rationale = "No confident automated fix is available."

        proposals.append(
            FixProposal(
                anomaly_id=anomaly.anomaly_id,
                action=action,
                column=anomaly.column,
                row_index=anomaly.row_index,
                current_value=current,
                proposed_value=proposed,
                rationale=rationale,
            )
        )
    return proposals


def apply_approved_fixes(df: pd.DataFrame, proposals: list[FixProposal]) -> pd.DataFrame:
    corrected = df.copy()
    for proposal in proposals:
        if proposal.approved is not True or proposal.action == FixAction.NO_OP:
            continue
        if proposal.row_index is None or proposal.column is None:
            continue
        if proposal.action in {FixAction.IMPUTE, FixAction.CLAMP, FixAction.MAP_VALUE}:
            corrected.at[proposal.row_index, proposal.column] = proposal.proposed_value
        elif proposal.action == FixAction.DROP_ROW:
            corrected = corrected.drop(index=proposal.row_index)
    return corrected


def _current_value(df: pd.DataFrame, row_index: int | None, column: str | None) -> Any | None:
    if row_index is None or column is None or column not in df.columns:
        return None
    value = df.at[row_index, column]
    return None if pd.isna(value) else value


def _impute_value(series: pd.Series) -> Any:
    if pd.api.types.is_numeric_dtype(series):
        return float(series.median())
    return _mode(series)


def _mode(series: pd.Series) -> Any:
    modes = series.dropna().mode()
    if modes.empty:
        return None
    value = modes.iloc[0]
    return value.item() if hasattr(value, "item") else value

