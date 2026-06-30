# Architecture

The copilot separates data access, analysis, recommendations, and approval into small modules.

## Agents

- `ProfilerAgent`: summarizes schema, nulls, cardinality, numeric stats, and sample rows.
- `AnomalyDetectorAgent`: combines validation failures with Isolation Forest outlier scores.
- `RootCauseAgent`: maps anomaly patterns to likely causes with confidence scores.
- `FixSuggestionAgent`: proposes typed corrections but never applies them directly.
- Optional LLM reasoning layer: when configured, the root-cause and fix agents call a model and parse JSON back into Pydantic objects. Human approval is still mandatory.

## Trace

Every run includes an ordered trace with the agent/tool name, action, input summary, output
summary, reasoning mode, and latency. The Streamlit dashboard renders this as an agent timeline
so users can inspect how a result was produced.

## Tools

Tools expose a small `ToolSpec` contract with a name, description, input schema, and callable function. This keeps integrations easy to adapt to MCP, LangChain, or Agno.

## Approval

Fixes move into an approval queue. The API can approve or reject each proposal, and the correction engine only applies approved fixes.
