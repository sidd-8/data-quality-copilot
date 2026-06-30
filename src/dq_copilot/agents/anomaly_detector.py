from __future__ import annotations

import pandas as pd

from dq_copilot.core.anomaly import detect_anomalies
from dq_copilot.core.models import Anomaly, ValidationIssue


class AnomalyDetectorAgent:
    name = "anomaly_detector_agent"

    def run(self, df: pd.DataFrame, validation_issues: list[ValidationIssue]) -> list[Anomaly]:
        return detect_anomalies(df, validation_issues)

