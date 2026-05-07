from __future__ import annotations

import json
from typing import Any


class PromptBuilder:
    def build(
        self,
        goal: str,
        current_state: dict[str, Any],
        path_summaries: list[dict[str, Any]],
        retrieved_memories: dict[str, list[dict[str, Any]]],
        task_subgraph: dict[str, Any],
    ) -> str:
        payload = {
            "goal": goal,
            "current_state": current_state,
            "candidate_paths": path_summaries,
            "retrieved_memories": retrieved_memories,
            "task_subgraph": task_subgraph,
        }
        return (
            "You are a semantic navigation decision agent.\n"
            "Select exactly one path from the provided candidate paths.\n"
            "Do not invent paths, waypoints, or locations.\n"
            "Decision priority:\n"
            "1. Safety and traversability are mandatory.\n"
            "2. Avoid blocked paths and already failed regions.\n"
            "3. Prefer semantic relevance to the target object.\n"
            "4. Prefer successful retrieved memories and avoid repeated failures.\n"
            "5. If candidates are similar, choose the shorter lower-risk path.\n\n"
            "Return strict JSON with selected_path, selected_waypoint, decision, reason, "
            "confidence, fallback_path, and rejected_paths.\n\n"
            f"Input:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )
