# Data Quality Copilot

An open-source data quality copilot that profiles datasets, validates rules, detects anomalies, explains likely causes, proposes corrections, and requires human approval before applying changes.

## Core Capabilities

- Multi-agent workflow: profiler, anomaly detector, root-cause analyst, and fix-suggestion agent.
- MCP-style tool integrations for CSV, SQL via DuckDB/Postgres-ready interface, S3-like local object storage, and Slack/email mock alerts.
- Validation rules plus ML-based anomaly detection.
- Human approval queue before corrections are applied.
- Evaluation dashboard for false positives, precision/recall, and latency.
- FastAPI service and Streamlit dashboard.
- Optional Great Expectations expectation-suite export plus LangChain/Agno tool adapters.
- Optional LLM reasoning layer for root-cause explanations and fix proposals.
- Agent trace timeline with per-step inputs, outputs, mode, and latency.

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the API:

```bash
uvicorn dq_copilot.api.main:app --reload
```

Run the dashboard:

```bash
streamlit run src/dq_copilot/dashboard/app.py
```

The dashboard includes dataset upload, run history, agent timeline, anomaly cards, human
approval controls, before/after preview, and evaluation metrics.

Run the demo pipeline:

```bash
dq-copilot-demo data/customer_orders.csv
```

Enable LLM reasoning:

```bash
uv sync --extra llm
export DQ_COPILOT_LLM_PROVIDER=openai
export DQ_COPILOT_REASONING=llm
export OPENAI_API_KEY=...
dq-copilot-demo data/customer_orders.csv --reasoning llm
```

LLM reasoning is optional. Without it, the app uses deterministic heuristics plus ML anomaly detection.

## API Flow

1. `POST /runs` with a CSV path, optional validation rules, and `reasoning` set to `deterministic`, `auto`, or `llm`.
2. Review anomalies, likely causes, and proposed fixes in the response.
3. `POST /approvals/{run_id}` to approve or reject specific proposed fixes.
4. `POST /runs/{run_id}/apply` applies only approved fixes.
5. `GET /metrics` returns precision, recall, false positives, and latency summaries.

## Architecture

```mermaid
flowchart LR
    A["CSV / SQL / S3 Tool"] --> B["Profiler Agent"]
    B --> C["Validation Rules"]
    B --> D["ML Anomaly Detector"]
    C --> E["Root-Cause Agent"]
    D --> E
    E --> F["Fix-Suggestion Agent"]
    F --> G["Human Approval Queue"]
    F --> K["Agent Trace"]
    G --> H["Apply Corrections"]
    G --> I["Slack / Email Mock Alerts"]
    H --> J["Evaluation Dashboard"]
```

## Project Status

This repository is intentionally lightweight and local-first. The integration interfaces are shaped like tools so they can be exposed through an MCP server, LangChain tools, or Agno tools without changing the core workflow.

Great Expectations export is available through `dq_copilot.integrations.great_expectations.rules_to_expectation_suite`.
