from __future__ import annotations

from typing import Any


def build_change_memory(
    memory_id: str,
    location: str,
    change_type: str,
    old_state: str,
    new_state: str,
    navigation_impact: str,
    affected_paths: list[str] | None = None,
    affected_regions: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "memory_id": memory_id,
        "type": "change",
        "location": location,
        "change_type": change_type,
        "old_state": old_state,
        "new_state": new_state,
        "navigation_impact": navigation_impact,
        "affected_paths": affected_paths or [],
        "affected_regions": affected_regions or [],
    }
