from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from dq_copilot.tools.base import Tool, ToolSpec


class MockAlertClient:
    def __init__(self, log_path: str = ".storage/alerts.log") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def send_slack(self, channel: str, message: str) -> str:
        return self._write("slack", channel, message)

    def send_email(self, to: str, subject: str, body: str) -> str:
        return self._write("email", to, f"{subject}\n{body}")

    def _write(self, kind: str, target: str, message: str) -> str:
        stamp = datetime.now(timezone.utc).isoformat()
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{stamp}\t{kind}\t{target}\t{message}\n")
        return str(self.log_path)


def alert_tools(client: MockAlertClient | None = None) -> list[Tool]:
    client = client or MockAlertClient()
    return [
        Tool(
            ToolSpec(
                name="slack.send",
                description="Send a mock Slack alert to the local alert log.",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            client.send_slack,
        ),
        Tool(
            ToolSpec(
                name="email.send",
                description="Send a mock email alert to the local alert log.",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            client.send_email,
        ),
    ]

