from __future__ import annotations

from dq_copilot.core.metrics import MetricsStore
from dq_copilot.core.models import EvaluationRecord
from dq_copilot.tools.registry import mcp_tool_descriptors


def test_metrics_summary() -> None:
    store = MetricsStore()
    store.add(EvaluationRecord(run_id="a", true_positives=8, false_positives=2, false_negatives=1, latency_ms=25))
    store.add(EvaluationRecord(run_id="b", true_positives=2, false_positives=0, false_negatives=3, latency_ms=75))

    summary = store.summary()

    assert summary.runs == 2
    assert summary.false_positives == 2
    assert round(summary.precision, 2) == 0.83
    assert round(summary.recall, 2) == 0.71
    assert summary.p95_latency_ms == 75


def test_mcp_tool_descriptors_include_integrations() -> None:
    names = {descriptor["name"] for descriptor in mcp_tool_descriptors()}

    assert {"csv.read", "csv.write", "sql.query", "s3.put_object", "s3.get_object", "slack.send", "email.send"} <= names

