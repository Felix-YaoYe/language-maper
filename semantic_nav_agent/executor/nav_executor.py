from __future__ import annotations

from typing import Any


class NavigationExecutor:
    """Placeholder executor for offline demos."""

    def build_command(self, decision: dict[str, Any]) -> dict[str, Any]:
        return {
            "path_id": decision["selected_path"],
            "waypoint": decision["selected_waypoint"],
            "action": decision.get("decision", "explore"),
        }
