from __future__ import annotations

import json

from dq_copilot.core.fixes import explain_root_causes
from dq_copilot.core.llm import LLMReasoner
from dq_copilot.core.models import Anomaly, RootCause


class RootCauseAgent:
    name = "root_cause_agent"

    def __init__(self, llm: LLMReasoner | None = None) -> None:
        self.llm = llm

    def run(
        self,
        anomalies: list[Anomaly],
        use_llm: bool = False,
        require_llm_success: bool = False,
    ) -> list[RootCause]:
        if use_llm and self.llm:
            try:
                causes = self._run_llm(anomalies)
                if causes:
                    return causes
                raise ValueError("LLM returned no root causes.")
            except Exception:
                if require_llm_success:
                    raise
        return explain_root_causes(anomalies)

    def _run_llm(self, anomalies: list[Anomaly]) -> list[RootCause]:
        payload = [anomaly.model_dump(mode="json") for anomaly in anomalies]
        response = self.llm.complete_json(
            system_prompt=(
                "You are a data quality root-cause analyst. Return JSON only. "
                "For each anomaly, infer the most likely operational cause, confidence from 0 to 1, "
                "and a concise rationale. Do not invent columns or row indexes."
            ),
            user_prompt=json.dumps(
                {
                    "anomalies": payload,
                    "output_schema": {
                        "root_causes": [
                            {
                                "anomaly_id": "string",
                                "cause": "string",
                                "confidence": "number",
                                "rationale": "string",
                            }
                        ]
                    },
                }
            ),
        )
        return [RootCause.model_validate(item) for item in response.get("root_causes", [])]
