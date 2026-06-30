from __future__ import annotations

import pandas as pd
import json

from dq_copilot.core.fixes import propose_fixes
from dq_copilot.core.llm import LLMReasoner
from dq_copilot.core.models import Anomaly, FixAction, FixProposal


class FixSuggestionAgent:
    name = "fix_suggestion_agent"

    def __init__(self, llm: LLMReasoner | None = None) -> None:
        self.llm = llm

    def run(
        self,
        df: pd.DataFrame,
        anomalies: list[Anomaly],
        use_llm: bool = False,
        require_llm_success: bool = False,
    ) -> list[FixProposal]:
        if use_llm and self.llm:
            try:
                proposals = self._run_llm(df, anomalies)
                if proposals:
                    return proposals
                raise ValueError("LLM returned no fix proposals.")
            except Exception:
                if require_llm_success:
                    raise
        return propose_fixes(df, anomalies)

    def _run_llm(self, df: pd.DataFrame, anomalies: list[Anomaly]) -> list[FixProposal]:
        profile = {
            "columns": list(df.columns),
            "dtypes": {column: str(dtype) for column, dtype in df.dtypes.items()},
            "sample_rows": df.head(5).astype(object).where(pd.notna(df), None).to_dict(orient="records"),
        }
        response = self.llm.complete_json(
            system_prompt=(
                "You are a careful data quality remediation agent. Return JSON only. "
                "Propose conservative fixes for anomalies. Every fix must require human approval. "
                "Use no_op when a correction is unsafe. Allowed actions are: "
                f"{', '.join(action.value for action in FixAction)}."
            ),
            user_prompt=json.dumps(
                {
                    "dataset_profile": profile,
                    "anomalies": [anomaly.model_dump(mode="json") for anomaly in anomalies],
                    "output_schema": {
                        "fix_proposals": [
                            {
                                "anomaly_id": "string",
                                "action": "impute|clamp|map_value|drop_row|no_op",
                                "column": "string|null",
                                "row_index": "integer|null",
                                "current_value": "any|null",
                                "proposed_value": "any|null",
                                "rationale": "string",
                                "requires_approval": True,
                                "approved": None,
                            }
                        ]
                    },
                }
            ),
        )
        proposals = []
        for item in response.get("fix_proposals", []):
            item["requires_approval"] = True
            item["approved"] = None
            proposals.append(FixProposal.model_validate(item))
        return proposals
