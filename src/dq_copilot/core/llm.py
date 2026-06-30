from __future__ import annotations

import json
import os
from typing import Any, Protocol


class LLMReasoner(Protocol):
    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        ...


class OpenAIReasoner:
    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install LLM support with: uv sync --extra llm") from exc

        self.model = model or os.getenv("DQ_COPILOT_LLM_MODEL", "gpt-4.1-mini")
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        try:
            response = self.client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                text={"format": {"type": "json_object"}},
            )
            return json.loads(response.output_text)
        except Exception:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
            content = response.choices[0].message.content or "{}"
            return json.loads(content)


def llm_from_env() -> LLMReasoner | None:
    if os.getenv("DQ_COPILOT_LLM_PROVIDER", "").lower() != "openai":
        return None
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        return OpenAIReasoner()
    except ImportError:
        return None


def wants_llm(reasoning: str) -> bool:
    if reasoning == "llm":
        return True
    if reasoning == "deterministic":
        return False
    return os.getenv("DQ_COPILOT_REASONING", "deterministic").lower() == "llm"
