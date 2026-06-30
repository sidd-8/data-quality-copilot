from __future__ import annotations

import shutil
from pathlib import Path

from dq_copilot.tools.base import Tool, ToolSpec


class LocalObjectStorage:
    def __init__(self, root: str = ".storage/objects") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put_object(self, bucket: str, key: str, source_path: str) -> str:
        destination = self.root / bucket / key
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, destination)
        return f"s3://{bucket}/{key}"

    def get_object(self, uri: str) -> str:
        bucket, key = uri.removeprefix("s3://").split("/", 1)
        return str(self.root / bucket / key)

    def list_objects(self, bucket: str) -> list[str]:
        base = self.root / bucket
        if not base.exists():
            return []
        return [str(path.relative_to(base)) for path in base.rglob("*") if path.is_file()]


def storage_tools(storage: LocalObjectStorage | None = None) -> list[Tool]:
    storage = storage or LocalObjectStorage()
    return [
        Tool(
            ToolSpec(
                name="s3.put_object",
                description="Store a local file in S3-like local object storage.",
                input_schema={"type": "object", "properties": {}, "required": []},
            ),
            storage.put_object,
        ),
        Tool(
            ToolSpec(
                name="s3.get_object",
                description="Resolve an S3-like URI to a local file path.",
                input_schema={"type": "object", "properties": {"uri": {"type": "string"}}, "required": ["uri"]},
            ),
            storage.get_object,
        ),
    ]

