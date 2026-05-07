from __future__ import annotations

from typing import Any

from semantic_nav_agent.planner.path_utils import CandidatePath


class ChangeAnalyzer:
    """Attach active change-memory impact to candidate paths."""

    def analyze(self, path: CandidatePath, active_changes: list[dict[str, Any]]) -> dict[str, str]:
        matched: list[dict[str, Any]] = []
        path_regions = set(path.region_sequence)

        for change in active_changes:
            affected_paths = set(change.get("affected_paths", []))
            affected_regions = set(change.get("affected_regions", []))
            location = change.get("location")

            if affected_paths:
                if path.path_id in affected_paths:
                    matched.append(change)
                continue

            if affected_regions.intersection(path_regions):
                matched.append(change)
                continue
            if location and location in path_regions:
                matched.append(change)

        if not matched:
            return {
                "status": "no_blocking_change",
                "impact": "none",
                "description": "No active obstacle or topology change affects this path.",
            }

        blocking = [
            item
            for item in matched
            if "block" in str(item.get("change_type", "")).lower()
            or "block" in str(item.get("new_state", "")).lower()
            or item.get("navigation_impact_level") == "high"
        ]
        strongest = blocking[0] if blocking else matched[0]
        status = "blocked" if blocking else "changed"
        impact = "high" if blocking else str(strongest.get("navigation_impact_level", "medium"))
        description = strongest.get("navigation_impact") or strongest.get("text") or "A relevant change affects this path."
        return {"status": status, "impact": impact, "description": description}
