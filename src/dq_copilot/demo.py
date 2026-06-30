from __future__ import annotations

import argparse
import json

from dq_copilot.core.models import DataSource, RunRequest
from dq_copilot.core.workflow import DataQualityWorkflow


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the data quality copilot demo.")
    parser.add_argument("csv_path", help="Path to a CSV dataset")
    parser.add_argument(
        "--reasoning",
        choices=["auto", "deterministic", "llm"],
        default="auto",
        help="Use deterministic heuristics, configured LLM reasoning, or env-controlled auto mode.",
    )
    args = parser.parse_args()

    workflow = DataQualityWorkflow()
    result = workflow.run(
        RunRequest(source=DataSource(kind="csv", uri=args.csv_path), reasoning=args.reasoning)
    )
    print(json.dumps(result.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
