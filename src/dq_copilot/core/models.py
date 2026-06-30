from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class DataSource(BaseModel):
    kind: Literal["csv", "sql", "s3"] = "csv"
    uri: str
    table: str | None = None
    query: str | None = None


class ValidationRule(BaseModel):
    column: str
    rule: Literal["not_null", "non_negative", "allowed_values", "min", "max", "unique"]
    value: Any | None = None
    severity: Severity = Severity.MEDIUM


class ValidationIssue(BaseModel):
    issue_id: str = Field(default_factory=lambda: str(uuid4()))
    column: str
    rule: str
    row_index: int | None = None
    observed_value: Any | None = None
    message: str
    severity: Severity = Severity.MEDIUM


class ColumnProfile(BaseModel):
    dtype: str
    null_count: int
    null_rate: float
    distinct_count: int
    min: float | str | None = None
    max: float | str | None = None
    mean: float | None = None


class DatasetProfile(BaseModel):
    row_count: int
    column_count: int
    columns: dict[str, ColumnProfile]
    sample_rows: list[dict[str, Any]]


class Anomaly(BaseModel):
    anomaly_id: str = Field(default_factory=lambda: str(uuid4()))
    row_index: int | None = None
    column: str | None = None
    kind: Literal["validation", "ml_outlier", "schema"] = "validation"
    score: float = 1.0
    severity: Severity = Severity.MEDIUM
    message: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class RootCause(BaseModel):
    anomaly_id: str
    cause: str
    confidence: float
    rationale: str


class FixAction(str, Enum):
    IMPUTE = "impute"
    CLAMP = "clamp"
    MAP_VALUE = "map_value"
    DROP_ROW = "drop_row"
    NO_OP = "no_op"


class FixProposal(BaseModel):
    proposal_id: str = Field(default_factory=lambda: str(uuid4()))
    anomaly_id: str
    action: FixAction
    column: str | None = None
    row_index: int | None = None
    current_value: Any | None = None
    proposed_value: Any | None = None
    rationale: str
    requires_approval: bool = True
    approved: bool | None = None


class AgentTraceEvent(BaseModel):
    agent: str
    action: str
    input_summary: str
    output_summary: str
    latency_ms: float
    mode: Literal["deterministic", "llm", "tool"] = "deterministic"
    metadata: dict[str, Any] = Field(default_factory=dict)


class RunRequest(BaseModel):
    source: DataSource
    rules: list[ValidationRule] = Field(default_factory=list)
    alert_channels: list[Literal["slack", "email"]] = Field(default_factory=list)
    reasoning: Literal["auto", "deterministic", "llm"] = "auto"


class RunResult(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: DataSource
    profile: DatasetProfile
    validation_issues: list[ValidationIssue]
    anomalies: list[Anomaly]
    root_causes: list[RootCause]
    fix_proposals: list[FixProposal]
    trace: list[AgentTraceEvent] = Field(default_factory=list)
    latency_ms: float


class ApprovalDecision(BaseModel):
    proposal_id: str
    approved: bool
    reviewer: str = "human"
    note: str | None = None


class EvaluationRecord(BaseModel):
    run_id: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    latency_ms: float = 0.0

    @property
    def precision(self) -> float:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom else 0.0


class MetricsSummary(BaseModel):
    runs: int
    false_positives: int
    precision: float
    recall: float
    p50_latency_ms: float
    p95_latency_ms: float
