from __future__ import annotations

import statistics

from dq_copilot.core.models import EvaluationRecord, MetricsSummary


class MetricsStore:
    def __init__(self) -> None:
        self._records: list[EvaluationRecord] = []

    def add(self, record: EvaluationRecord) -> None:
        self._records.append(record)

    def all(self) -> list[EvaluationRecord]:
        return list(self._records)

    def summary(self) -> MetricsSummary:
        if not self._records:
            return MetricsSummary(
                runs=0,
                false_positives=0,
                precision=0,
                recall=0,
                p50_latency_ms=0,
                p95_latency_ms=0,
            )

        tp = sum(record.true_positives for record in self._records)
        fp = sum(record.false_positives for record in self._records)
        fn = sum(record.false_negatives for record in self._records)
        latencies = sorted(record.latency_ms for record in self._records)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        p50 = statistics.median(latencies)
        p95_index = min(len(latencies) - 1, int(round((len(latencies) - 1) * 0.95)))

        return MetricsSummary(
            runs=len(self._records),
            false_positives=fp,
            precision=precision,
            recall=recall,
            p50_latency_ms=p50,
            p95_latency_ms=latencies[p95_index],
        )

