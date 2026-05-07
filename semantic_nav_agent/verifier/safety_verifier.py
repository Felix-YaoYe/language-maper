from __future__ import annotations

from typing import Any

from semantic_nav_agent.maps.occupancy_map import OccupancyMap


class SafetyVerifier:
    def __init__(self, occupancy_map: OccupancyMap | None = None):
        self.occupancy_map = occupancy_map

    def verify(self, decision: dict[str, Any], candidate_paths: list[dict[str, Any]]) -> dict[str, Any]:
        by_id = {path["path_id"]: path for path in candidate_paths}
        selected_id = decision.get("selected_path")
        if selected_id not in by_id:
            return {"passed": False, "message": "Selected path is not in candidate set."}

        path = by_id[selected_id]
        if path["traversability"] != "free":
            return {"passed": False, "message": "Selected path is not traversable."}
        if path["risk"] == "high":
            return {"passed": False, "message": "Selected path risk is too high."}
        if path.get("blocked", False) or path["change_impact"]["status"] == "blocked":
            return {"passed": False, "message": "Selected path is blocked by an active change."}
        if decision.get("fallback_path") and decision["fallback_path"] not in by_id:
            return {"passed": False, "message": "Fallback path is not in candidate set."}

        waypoint = decision.get("selected_waypoint")
        if self.occupancy_map is not None and waypoint:
            cell = (int(round(waypoint[0])), int(round(waypoint[1])))
            if not self.occupancy_map.is_free(cell):
                return {"passed": False, "message": "Selected waypoint is not in free space."}

        return {"passed": True, "message": "Decision verified."}

    def repair(
        self,
        decision: dict[str, Any],
        candidate_paths: list[dict[str, Any]],
    ) -> dict[str, Any]:
        ranked = sorted(candidate_paths, key=lambda item: item["final_score"], reverse=True)
        for path in ranked:
            repaired = {
                **decision,
                "selected_path": path["path_id"],
                "selected_waypoint": path["selected_waypoint"],
                "fallback_path": self._next_safe_fallback(path["path_id"], ranked),
                "reason": f"Original decision failed verification. Repaired to {path['path_id']}: {path['semantic_relevance']['reason']}",
                "confidence": min(float(decision.get("confidence", 0.6)), 0.7),
            }
            verification = self.verify(repaired, candidate_paths)
            if verification["passed"]:
                return {"decision": repaired, "verification": verification}
        return {
            "decision": decision,
            "verification": {"passed": False, "message": "No safe candidate path is available."},
        }

    def _next_safe_fallback(self, selected_id: str, ranked: list[dict[str, Any]]) -> str | None:
        for path in ranked:
            if path["path_id"] == selected_id:
                continue
            if path["traversability"] == "free" and path["risk"] != "high" and not path.get("blocked", False):
                return path["path_id"]
        return None
