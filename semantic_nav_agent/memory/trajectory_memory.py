from __future__ import annotations

from typing import Any


def build_trajectory_memory(
    memory_id: str,
    goal: str,
    selected_path: str,
    passed_regions: list[str],
    observed_objects: list[str],
    result: str,
    found_target: bool,
    text: str,
) -> dict[str, Any]:
    return {
        "memory_id": memory_id,
        "type": "trajectory",
        "goal": goal,
        "selected_path": selected_path,
        "passed_regions": passed_regions,
        "observed_objects": observed_objects,
        "result": result,
        "found_target": found_target,
        "text": text,
    }
