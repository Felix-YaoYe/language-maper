from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MemoryStore:
    def __init__(self, memories: list[dict[str, Any]]):
        self.memories = memories

    @classmethod
    def from_file(cls, path: str | Path) -> "MemoryStore":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            memories = data.get("memories", [])
        else:
            memories = data
        return cls(memories)

    def by_type(self, memory_type: str) -> list[dict[str, Any]]:
        return [item for item in self.memories if item.get("type") == memory_type]

    def active_changes(self, active_ids: list[str] | None = None) -> list[dict[str, Any]]:
        changes = self.by_type("change")
        if active_ids is not None:
            active_set = set(active_ids)
            return [item for item in changes if item.get("memory_id") in active_set]
        return [item for item in changes if item.get("active", False)]
