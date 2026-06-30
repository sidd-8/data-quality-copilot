from __future__ import annotations

from typing import Iterable

import pandas as pd

from dq_copilot.core.models import Severity, ValidationIssue, ValidationRule


DEFAULT_RULES = [
    ValidationRule(column="amount", rule="not_null", severity=Severity.HIGH),
    ValidationRule(column="amount", rule="non_negative", severity=Severity.HIGH),
    ValidationRule(column="quantity", rule="non_negative", severity=Severity.MEDIUM),
    ValidationRule(
        column="status",
        rule="allowed_values",
        value=["shipped", "processing", "cancelled", "returned"],
        severity=Severity.MEDIUM,
    ),
]


def validate_dataframe(
    df: pd.DataFrame, rules: Iterable[ValidationRule] | None = None
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for rule in list(rules or []) or DEFAULT_RULES:
        if rule.column not in df.columns:
            issues.append(
                ValidationIssue(
                    column=rule.column,
                    rule="schema",
                    message=f"Column '{rule.column}' is missing.",
                    severity=Severity.CRITICAL,
                )
            )
            continue

        series = df[rule.column]
        if rule.rule == "not_null":
            mask = series.isna()
        elif rule.rule == "non_negative":
            mask = pd.to_numeric(series, errors="coerce") < 0
        elif rule.rule == "allowed_values":
            allowed = set(rule.value or [])
            mask = ~series.isna() & ~series.isin(allowed)
        elif rule.rule == "min":
            mask = pd.to_numeric(series, errors="coerce") < float(rule.value)
        elif rule.rule == "max":
            mask = pd.to_numeric(series, errors="coerce") > float(rule.value)
        elif rule.rule == "unique":
            mask = series.duplicated(keep=False)
        else:
            continue

        for row_index in df.index[mask].tolist():
            value = df.at[row_index, rule.column]
            issues.append(
                ValidationIssue(
                    column=rule.column,
                    rule=rule.rule,
                    row_index=int(row_index),
                    observed_value=None if pd.isna(value) else value,
                    message=_message(rule, value),
                    severity=rule.severity,
                )
            )
    return issues


def _message(rule: ValidationRule, value: object) -> str:
    if rule.rule == "not_null":
        return f"'{rule.column}' is null but must be populated."
    if rule.rule == "non_negative":
        return f"'{rule.column}' has negative value {value}."
    if rule.rule == "allowed_values":
        return f"'{rule.column}' has unexpected value {value!r}."
    if rule.rule == "min":
        return f"'{rule.column}' is below minimum {rule.value}."
    if rule.rule == "max":
        return f"'{rule.column}' is above maximum {rule.value}."
    if rule.rule == "unique":
        return f"'{rule.column}' contains a duplicate value {value!r}."
    return f"'{rule.column}' failed {rule.rule}."

