from __future__ import annotations

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from dq_copilot.core.metrics import MetricsStore
from dq_copilot.core.models import ApprovalDecision, MetricsSummary, RunRequest, RunResult
from dq_copilot.core.workflow import DataQualityWorkflow, InMemoryRunStore
from dq_copilot.tools.registry import mcp_tool_descriptors

app = FastAPI(
    title="Data Quality Copilot",
    version="0.1.0",
    description="Validate datasets, detect anomalies, explain likely causes, and propose human-approved fixes.",
)

store = InMemoryRunStore()
metrics = MetricsStore()
workflow = DataQualityWorkflow(store=store, metrics=metrics)


class ApprovalRequest(BaseModel):
    decisions: list[ApprovalDecision]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/tools")
def tools() -> list[dict]:
    return mcp_tool_descriptors()


@app.post("/runs", response_model=RunResult)
def create_run(request: RunRequest) -> RunResult:
    try:
        return workflow.run(request)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/runs/{run_id}", response_model=RunResult)
def get_run(run_id: str) -> RunResult:
    try:
        return store.get_result(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc


@app.post("/approvals/{run_id}", response_model=RunResult)
def approve_run(run_id: str, request: ApprovalRequest) -> RunResult:
    try:
        return workflow.approve(run_id, request.decisions)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc


@app.post("/runs/{run_id}/apply")
def apply_run(run_id: str) -> dict[str, str | int]:
    try:
        return workflow.apply(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Run not found") from exc


@app.get("/metrics", response_model=MetricsSummary)
def get_metrics() -> MetricsSummary:
    return metrics.summary()


def run() -> None:
    uvicorn.run("dq_copilot.api.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    run()
