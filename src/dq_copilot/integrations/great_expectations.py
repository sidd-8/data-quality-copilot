from __future__ import annotations

from typing import Any

from dq_copilot.core.models import ValidationRule


def rules_to_expectation_suite(rules: list[ValidationRule]) -> dict[str, Any]:
    expectations = []
    for rule in rules:
        if rule.rule == "not_null":
            expectation_type = "expect_column_values_to_not_be_null"
            kwargs = {"column": rule.column}
        elif rule.rule == "non_negative":
            expectation_type = "expect_column_values_to_be_between"
            kwargs = {"column": rule.column, "min_value": 0}
        elif rule.rule == "allowed_values":
            expectation_type = "expect_column_values_to_be_in_set"
            kwargs = {"column": rule.column, "value_set": rule.value or []}
        elif rule.rule == "min":
            expectation_type = "expect_column_values_to_be_between"
            kwargs = {"column": rule.column, "min_value": rule.value}
        elif rule.rule == "max":
            expectation_type = "expect_column_values_to_be_between"
            kwargs = {"column": rule.column, "max_value": rule.value}
        elif rule.rule == "unique":
            expectation_type = "expect_column_values_to_be_unique"
            kwargs = {"column": rule.column}
        else:
            continue
        expectations.append({"expectation_type": expectation_type, "kwargs": kwargs})

    return {
        "expectation_suite_name": "dq_copilot_suite",
        "expectations": expectations,
        "meta": {"created_by": "data-quality-copilot"},
    }
