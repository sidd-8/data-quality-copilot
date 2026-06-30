from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dq_copilot.core.models import ApprovalDecision, DataSource, RunRequest, RunResult
from dq_copilot.core.workflow import DataQualityWorkflow


UPLOAD_DIR = Path(".storage/uploads")


st.set_page_config(page_title="Data Quality Copilot", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        background: #ffffff;
    }
    .trace-step {
        border-left: 3px solid #2563eb;
        padding: 0.15rem 0 0.75rem 0.85rem;
        margin-bottom: 0.4rem;
    }
    .trace-step small {color: #64748b;}
    .severity-high, .severity-critical {
        color: #991b1b;
        font-weight: 700;
    }
    .severity-medium {
        color: #92400e;
        font-weight: 700;
    }
    .severity-low {
        color: #166534;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    if "workflow" not in st.session_state:
        st.session_state.workflow = DataQualityWorkflow()
    if "selected_run_id" not in st.session_state:
        st.session_state.selected_run_id = None


def save_upload(uploaded_file: Any) -> str:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / uploaded_file.name
    destination.write_bytes(uploaded_file.getbuffer())
    return str(destination)


def result_options() -> dict[str, RunResult]:
    workflow: DataQualityWorkflow = st.session_state.workflow
    return {
        f"{result.created_at.strftime('%H:%M:%S')} | {result.source.uri} | "
        f"{len(result.anomalies)} anomalies": result
        for result in workflow.store.list_results()
    }


def selected_result() -> RunResult | None:
    workflow: DataQualityWorkflow = st.session_state.workflow
    if st.session_state.selected_run_id is None:
        results = workflow.store.list_results()
        return results[0] if results else None
    try:
        return workflow.store.get_result(st.session_state.selected_run_id)
    except KeyError:
        return None


def dataframe_from_models(items: list[Any]) -> pd.DataFrame:
    return pd.DataFrame([item.model_dump(mode="json") for item in items])


def render_trace(result: RunResult) -> None:
    for index, event in enumerate(result.trace, start=1):
        st.markdown(
            f"""
            <div class="trace-step">
              <strong>{index}. {event.agent}</strong>
              <small> | {event.action} | {event.mode} | {event.latency_ms:.0f} ms</small><br/>
              <small>Input: {event.input_summary}</small><br/>
              {event.output_summary}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_anomaly_cards(result: RunResult) -> None:
    cause_by_anomaly = {cause.anomaly_id: cause for cause in result.root_causes}
    for anomaly in result.anomalies:
        cause = cause_by_anomaly.get(anomaly.anomaly_id)
        severity_class = f"severity-{anomaly.severity.value}"
        with st.container(border=True):
            left, right = st.columns([0.72, 0.28])
            with left:
                st.markdown(
                    f"<span class='{severity_class}'>{anomaly.severity.value.upper()}</span> "
                    f"**{anomaly.kind}** on `{anomaly.column}` at row `{anomaly.row_index}`",
                    unsafe_allow_html=True,
                )
                st.write(anomaly.message)
                if cause:
                    st.caption(
                        f"Likely cause: {cause.cause} "
                        f"({cause.confidence:.0%}) - {cause.rationale}"
                    )
            with right:
                st.metric("Score", f"{anomaly.score:.2f}")


def render_approval_queue(result: RunResult) -> None:
    workflow: DataQualityWorkflow = st.session_state.workflow
    decisions: list[ApprovalDecision] = []
    proposal_rows = []

    for proposal in result.fix_proposals:
        proposal_rows.append(
            {
                "proposal_id": proposal.proposal_id,
                "action": proposal.action.value,
                "row": proposal.row_index,
                "column": proposal.column,
                "current": proposal.current_value,
                "proposed": proposal.proposed_value,
                "approved": proposal.approved,
            }
        )
        with st.container(border=True):
            title = f"{proposal.action.value.upper()} row {proposal.row_index}, column {proposal.column}"
            st.markdown(f"**{title}**")
            st.write(proposal.rationale)
            st.caption(f"Current: {proposal.current_value} | Proposed: {proposal.proposed_value}")
            approved = st.toggle(
                "Approve this fix",
                value=proposal.approved is True,
                key=f"approve-{result.run_id}-{proposal.proposal_id}",
                disabled=proposal.action.value == "no_op",
            )
            decisions.append(ApprovalDecision(proposal_id=proposal.proposal_id, approved=approved))

    st.dataframe(pd.DataFrame(proposal_rows), use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    if left.button("Save approval decisions", type="primary", use_container_width=True):
        updated = workflow.approve(result.run_id, decisions)
        st.session_state.selected_run_id = updated.run_id
        st.success("Approval decisions saved.")
        st.rerun()
    if right.button("Apply approved fixes", use_container_width=True):
        outcome = workflow.apply(result.run_id)
        st.success(f"Applied {outcome['applied_fixes']} fixes to {outcome['output_path']}.")


def render_before_after(result: RunResult) -> None:
    workflow: DataQualityWorkflow = st.session_state.workflow
    original = workflow.store.get_frame(result.run_id)
    corrected = workflow.store.get_corrected_frame(result.run_id)

    left, right = st.columns(2)
    with left:
        st.subheader("Original")
        st.dataframe(original.head(50), use_container_width=True)
    with right:
        st.subheader("Corrected preview")
        if corrected is None:
            preview = original.copy()
            approved = [proposal for proposal in result.fix_proposals if proposal.approved is True]
            for proposal in approved:
                if proposal.row_index is not None and proposal.column is not None:
                    preview.at[proposal.row_index, proposal.column] = proposal.proposed_value
            if approved:
                st.caption("Preview generated from approved fixes; not yet written.")
            else:
                st.caption("Approve fixes to preview changes.")
            st.dataframe(preview.head(50), use_container_width=True)
        else:
            st.caption("Written corrected dataset.")
            st.dataframe(corrected.head(50), use_container_width=True)


init_state()
workflow: DataQualityWorkflow = st.session_state.workflow

st.title("Data Quality Copilot")
st.caption(
    "Profile datasets, detect anomalies, explain likely causes, propose fixes, "
    "and keep humans in control before corrections are applied."
)

with st.sidebar:
    st.header("Run Analysis")
    source_mode = st.radio("Dataset source", ["Sample CSV", "Upload CSV", "CSV path"], index=0)
    uploaded_file = None
    csv_path = "data/customer_orders.csv"
    if source_mode == "Upload CSV":
        uploaded_file = st.file_uploader("Upload dataset", type=["csv"])
    elif source_mode == "CSV path":
        csv_path = st.text_input("CSV path", csv_path)
    else:
        st.caption("Using the included ecommerce demo dataset.")

    reasoning = st.selectbox("Reasoning mode", ["auto", "deterministic", "llm"], index=1)
    alert_slack = st.checkbox("Mock Slack alert", value=True)
    alert_email = st.checkbox("Mock email alert", value=False)
    run_clicked = st.button("Run agent workflow", type="primary", use_container_width=True)

    st.divider()
    st.header("Run History")
    options = result_options()
    if options:
        selected_label = st.selectbox("Previous runs", list(options.keys()))
        if st.button("Open selected run", use_container_width=True):
            st.session_state.selected_run_id = options[selected_label].run_id
            st.rerun()
    else:
        st.caption("No runs yet.")

if run_clicked:
    try:
        if uploaded_file is not None:
            csv_path = save_upload(uploaded_file)
        channels = []
        if alert_slack:
            channels.append("slack")
        if alert_email:
            channels.append("email")
        result = workflow.run(
            RunRequest(
                source=DataSource(kind="csv", uri=csv_path),
                alert_channels=channels,
                reasoning=reasoning,
            )
        )
        st.session_state.selected_run_id = result.run_id
        st.rerun()
    except Exception as exc:
        st.error(str(exc))

result = selected_result()
if result is None:
    st.info("Run the sample dataset from the sidebar to populate the dashboard.")
    st.stop()

summary = workflow.metrics.summary()
metric_a, metric_b, metric_c, metric_d, metric_e = st.columns(5)
metric_a.metric("Rows", result.profile.row_count)
metric_b.metric("Columns", result.profile.column_count)
metric_c.metric("Anomalies", len(result.anomalies))
metric_d.metric("Precision", f"{summary.precision:.2f}")
metric_e.metric("Latency", f"{result.latency_ms:.0f} ms")

st.caption(f"Run `{result.run_id}` | Source `{result.source.uri}` | Created {result.created_at}")

tabs = st.tabs(
    [
        "Agent Trace",
        "Dataset Profile",
        "Anomalies",
        "Approval & Fixes",
        "Before / After",
        "Evaluation",
    ]
)

with tabs[0]:
    st.subheader("Agent timeline")
    render_trace(result)
    st.dataframe(dataframe_from_models(result.trace), use_container_width=True, hide_index=True)

with tabs[1]:
    st.subheader("Schema and quality profile")
    profile_rows = [
        {"column": name, **profile.model_dump(mode="json")}
        for name, profile in result.profile.columns.items()
    ]
    st.dataframe(pd.DataFrame(profile_rows), use_container_width=True, hide_index=True)
    st.subheader("Sample rows")
    st.dataframe(pd.DataFrame(result.profile.sample_rows), use_container_width=True, hide_index=True)

with tabs[2]:
    st.subheader("Detected anomalies and likely causes")
    render_anomaly_cards(result)
    with st.expander("Raw anomaly records"):
        st.dataframe(dataframe_from_models(result.anomalies), use_container_width=True, hide_index=True)
    with st.expander("Root-cause records"):
        st.dataframe(dataframe_from_models(result.root_causes), use_container_width=True, hide_index=True)

with tabs[3]:
    st.subheader("Human approval queue")
    render_approval_queue(result)

with tabs[4]:
    render_before_after(result)

with tabs[5]:
    st.subheader("Evaluation dashboard")
    records = [
        record.model_dump() | {"precision": record.precision, "recall": record.recall}
        for record in workflow.metrics.all()
    ]
    metrics_df = pd.DataFrame(records)
    if metrics_df.empty:
        st.info("No evaluation records yet.")
    else:
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        st.line_chart(metrics_df[["latency_ms"]])
    st.json(summary.model_dump())
