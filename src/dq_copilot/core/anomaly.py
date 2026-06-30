from __future__ import annotations

import numpy as np
import pandas as pd

from dq_copilot.core.models import Anomaly, Severity, ValidationIssue


def detect_anomalies(
    df: pd.DataFrame,
    validation_issues: list[ValidationIssue],
    contamination: float = 0.08,
) -> list[Anomaly]:
    anomalies = [
        Anomaly(
            row_index=issue.row_index,
            column=issue.column,
            kind="validation",
            score=1.0,
            severity=issue.severity,
            message=issue.message,
            evidence={"rule": issue.rule, "observed_value": issue.observed_value},
        )
        for issue in validation_issues
    ]

    numeric_df = df.select_dtypes(include="number")
    if len(numeric_df) < 5 or numeric_df.empty:
        return anomalies

    try:
        scores, predictions = _isolation_forest_scores(numeric_df, contamination)
    except ImportError:
        scores, predictions = _robust_z_scores(numeric_df, contamination)

    score_min = float(np.min(scores))
    score_max = float(np.max(scores))
    spread = score_max - score_min or 1.0

    for pos, prediction in enumerate(predictions):
        if prediction != -1:
            continue
        row_index = int(numeric_df.index[pos])
        row = numeric_df.iloc[pos]
        z_scores = ((row - numeric_df.mean()) / numeric_df.std(ddof=0).replace(0, np.nan)).abs()
        top_column = str(z_scores.idxmax()) if not z_scores.dropna().empty else None
        normalized_score = 1.0 - ((float(scores[pos]) - score_min) / spread)
        anomalies.append(
            Anomaly(
                row_index=row_index,
                column=top_column,
                kind="ml_outlier",
                score=round(normalized_score, 4),
                severity=Severity.HIGH if normalized_score > 0.75 else Severity.MEDIUM,
                message=f"Row {row_index} is an ML-detected numeric outlier.",
                evidence={"numeric_values": row.to_dict(), "isolation_forest_score": float(scores[pos])},
            )
        )

    return anomalies


def _isolation_forest_scores(
    numeric_df: pd.DataFrame, contamination: float
) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.ensemble import IsolationForest
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        IsolationForest(contamination=contamination, random_state=42),
    )
    predictions = model.fit_predict(numeric_df)
    scores = model[-1].decision_function(model[:-1].transform(numeric_df))
    return scores, predictions


def _robust_z_scores(numeric_df: pd.DataFrame, contamination: float) -> tuple[np.ndarray, np.ndarray]:
    filled = numeric_df.fillna(numeric_df.median(numeric_only=True))
    median = filled.median()
    mad = (filled - median).abs().median().replace(0, np.nan)
    robust_z = ((filled - median).abs() / (1.4826 * mad)).fillna(0)
    row_scores = robust_z.max(axis=1).to_numpy()
    threshold = np.quantile(row_scores, max(0.0, 1.0 - contamination))
    predictions = np.where(row_scores >= max(3.5, threshold), -1, 1)
    # Lower is more anomalous, matching IsolationForest decision_function semantics.
    scores = -row_scores
    return scores, predictions
