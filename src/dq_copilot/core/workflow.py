from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import pandas as pd

from dq_copilot.agents import (
    AnomalyDetectorAgent,
    FixSuggestionAgent,
    ProfilerAgent,
    RootCauseAgent,
)
from dq_copilot.core.fixes import apply_approved_fixes
from dq_copilot.core.llm import LLMReasoner, llm_from_env, wants_llm
from dq_copilot.core.metrics import MetricsStore
from dq_copilot.core.models import (
    ApprovalDecision,
    AgentTraceEvent,
    DataSource,
    EvaluationRecord,
    FixProposal,
    RunRequest,
    RunResult,
)
from dq_copilot.core.validation import validate_dataframe
from dq_copilot.tools.alerts import MockAlertClient
from dq_copilot.tools.csv_tool import read_csv
from dq_copilot.tools.sql_tool import query_duckdb, register_csv_and_query
from dq_copilot.tools.storage_tool import LocalObjectStorage

T = TypeVar("T")


class InMemoryRunStore:
    def __init__(self) -> None:
        self.results: dict[str, RunResult] = {}
        self.frames: dict[str, pd.DataFrame] = {}
        self.corrected_frames: dict[str, pd.DataFrame] = {}

    def save(self, result: RunResult, frame: pd.DataFrame) -> None:
        self.results[result.run_id] = result
        self.frames[result.run_id] = frame

    def get_result(self, run_id: str) -> RunResult:
        return self.results[run_id]

    def get_frame(self, run_id: str) -> pd.DataFrame:
        return self.frames[run_id]

    def get_corrected_frame(self, run_id: str) -> pd.DataFrame | None:
        return self.corrected_frames.get(run_id)

    def list_results(self) -> list[RunResult]:
        return sorted(self.results.values(), key=lambda result: result.created_at, reverse=True)


class DataQualityWorkflow:
    def __init__(
        self,
        store: InMemoryRunStore | None = None,
        metrics: MetricsStore | None = None,
        storage: LocalObjectStorage | None = None,
        alerts: MockAlertClient | None = None,
        llm: LLMReasoner | None = None,
    ) -> None:
        self.store = store or InMemoryRunStore()
        self.metrics = metrics or MetricsStore()
        self.storage = storage or LocalObjectStorage()
        self.alerts = alerts or MockAlertClient()
        self.llm = llm or llm_from_env()
        self.profiler = ProfilerAgent()
        self.anomaly_detector = AnomalyDetectorAgent()
        self.root_cause = RootCauseAgent(llm=self.llm)
        self.fix_suggestion = FixSuggestionAgent(llm=self.llm)

    def run(self, request: RunRequest) -> RunResult:
        started = time.perf_counter()
        trace: list[AgentTraceEvent] = []
        use_llm = wants_llm(request.reasoning)
        if request.reasoning == "llm" and self.llm is None:
            raise RuntimeError(
                "LLM reasoning requested, but no LLM is configured. "
                "Set OPENAI_API_KEY and DQ_COPILOT_LLM_PROVIDER=openai, "
                "then install with `uv sync --extra llm`."
            )
        require_llm_success = request.reasoning == "llm"
        df = self._trace_step(
            trace,
            agent="source_tool",
            action="load_dataset",
            input_summary=f"{request.source.kind}: {request.source.uri}",
            mode="tool",
            fn=lambda: self._load_source(request.source),
            output_summary=lambda frame: f"Loaded {len(frame)} rows and {len(frame.columns)} columns.",
        )
        profile = self._trace_step(
            trace,
            agent=self.profiler.name,
            action="profile_dataset",
            input_summary=f"{len(df)} rows, {len(df.columns)} columns",
            fn=lambda: self.profiler.run(df),
            output_summary=lambda result: (
                f"Profiled {result.column_count} columns; "
                f"{sum(column.null_count for column in result.columns.values())} null values found."
            ),
        )
        validation_issues = self._trace_step(
            trace,
            agent="validation_rules",
            action="validate_dataset",
            input_summary=f"{len(request.rules) or 'default'} rules",
            fn=lambda: validate_dataframe(df, request.rules),
            output_summary=lambda result: f"Found {len(result)} validation issues.",
        )
        anomalies = self._trace_step(
            trace,
            agent=self.anomaly_detector.name,
            action="detect_anomalies",
            input_summary=f"{len(validation_issues)} validation issues plus numeric feature scan",
            fn=lambda: self.anomaly_detector.run(df, validation_issues),
            output_summary=lambda result: f"Detected {len(result)} total anomalies.",
        )
        reasoning_mode = "llm" if use_llm and self.llm else "deterministic"
        causes = self._trace_step(
            trace,
            agent=self.root_cause.name,
            action="explain_root_causes",
            input_summary=f"{len(anomalies)} anomalies",
            mode=reasoning_mode,
            fn=lambda: self.root_cause.run(
                anomalies,
                use_llm=use_llm,
                require_llm_success=require_llm_success,
            ),
            output_summary=lambda result: f"Generated {len(result)} root-cause explanations.",
        )
        proposals = self._trace_step(
            trace,
            agent=self.fix_suggestion.name,
            action="propose_fixes",
            input_summary=f"{len(anomalies)} anomalies and {len(causes)} explanations",
            mode=reasoning_mode,
            fn=lambda: self.fix_suggestion.run(
                df,
                anomalies,
                use_llm=use_llm,
                require_llm_success=require_llm_success,
            ),
            output_summary=lambda result: f"Prepared {len(result)} human-gated fix proposals.",
        )
        latency_ms = (time.perf_counter() - started) * 1000

        result = RunResult(
            source=request.source,
            profile=profile,
            validation_issues=validation_issues,
            anomalies=anomalies,
            root_causes=causes,
            fix_proposals=proposals,
            trace=trace,
            latency_ms=latency_ms,
        )
        self.store.save(result, df)
        self.metrics.add(
            EvaluationRecord(
                run_id=result.run_id,
                true_positives=len(anomalies),
                false_positives=0,
                false_negatives=0,
                latency_ms=latency_ms,
            )
        )
        self._alert(request, result)
        return result

    def approve(self, run_id: str, decisions: list[ApprovalDecision]) -> RunResult:
        result = self.store.get_result(run_id)
        decision_by_id = {decision.proposal_id: decision for decision in decisions}
        updated: list[FixProposal] = []
        for proposal in result.fix_proposals:
            if proposal.proposal_id in decision_by_id:
                proposal = proposal.model_copy(
                    update={"approved": decision_by_id[proposal.proposal_id].approved}
                )
            updated.append(proposal)
        result = result.model_copy(update={"fix_proposals": updated})
        self.store.results[run_id] = result
        return result

    def apply(self, run_id: str, output_path: str | None = None) -> dict[str, str | int]:
        result = self.store.get_result(run_id)
        df = self.store.get_frame(run_id)
        corrected = apply_approved_fixes(df, result.fix_proposals)
        self.store.corrected_frames[run_id] = corrected

        output = output_path or f".storage/corrected/{run_id}.csv"
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        corrected.to_csv(output, index=False)
        applied = sum(1 for proposal in result.fix_proposals if proposal.approved is True)
        return {"run_id": run_id, "applied_fixes": applied, "output_path": output}

    def _trace_step(
        self,
        trace: list[AgentTraceEvent],
        agent: str,
        action: str,
        input_summary: str,
        fn: Callable[[], T],
        output_summary: Callable[[T], str],
        mode: str = "deterministic",
        metadata: dict | None = None,
    ) -> T:
        started = time.perf_counter()
        result = fn()
        latency_ms = (time.perf_counter() - started) * 1000
        trace.append(
            AgentTraceEvent(
                agent=agent,
                action=action,
                input_summary=input_summary,
                output_summary=output_summary(result),
                latency_ms=latency_ms,
                mode=mode,
                metadata=metadata or {},
            )
        )
        return result

    def _load_source(self, source: DataSource) -> pd.DataFrame:
        if source.kind == "csv":
            return read_csv(source.uri)
        if source.kind == "s3":
            return read_csv(self.storage.get_object(source.uri))
        if source.kind == "sql":
            if source.uri.endswith(".csv") and source.query:
                return register_csv_and_query(source.uri, source.query, source.table or "dataset")
            return query_duckdb(source.query or f"SELECT * FROM {source.table}", source.uri)
        raise ValueError(f"Unsupported source kind: {source.kind}")

    def _alert(self, request: RunRequest, result: RunResult) -> None:
        if not result.anomalies:
            return
        message = f"Run {result.run_id} found {len(result.anomalies)} anomalies."
        if "slack" in request.alert_channels:
            self.alerts.send_slack("#data-quality", message)
        if "email" in request.alert_channels:
            self.alerts.send_email("data-quality@example.com", "Data quality anomalies", message)
