from __future__ import annotations

from typing import Any

from semantic_nav_agent.maps.occupancy_map import OccupancyMap
from semantic_nav_agent.maps.semantic_map import SemanticMap
from semantic_nav_agent.planner.path_utils import CandidatePath
from semantic_nav_agent.summarizer.semantic_scorer import SemanticScorer


class PathSummarizer:
    def __init__(self, semantic_map: SemanticMap, occupancy_map: OccupancyMap):
        self.semantic_map = semantic_map
        self.occupancy_map = occupancy_map
        self.semantic_scorer = SemanticScorer(semantic_map)

    def summarize(
        self,
        path: CandidatePath,
        goal: str,
        memories: list[dict[str, Any]] | None = None,
        change_impact: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        memories = memories or []
        change_impact = change_impact or {
            "status": "no_blocking_change",
            "impact": "none",
            "description": "No active obstacle or topology change affects this path.",
        }

        stats = self.occupancy_map.path_stats(path.waypoints)
        passed_regions = path.region_sequence
        nearby_objects = self.semantic_map.get_nearby_objects(path)
        semantic_relevance = self.semantic_scorer.score(goal, passed_regions, nearby_objects)
        memory_support = self._memory_support(memories)

        risk = self._risk_level(stats, change_impact)
        geo_score = 1.0 / (path.length + 1.0)
        risk_penalty = {"low": 0.05, "medium": 0.35, "high": 1.0}[risk]
        final_score = (
            0.35 * semantic_relevance["score"]
            + 0.25 * memory_support["score"]
            + 0.25 * geo_score
            - 0.15 * risk_penalty
        )

        traversability = stats["traversability"]
        if change_impact["status"] == "blocked":
            traversability = "blocked"

        return {
            "path_id": path.path_id,
            "path_type": path.path_type,
            "start": path.start,
            "end": path.end,
            "selected_waypoint": path.selected_waypoint,
            "length": round(path.length, 3),
            "estimated_time": round(path.length / 0.25, 1),
            "number_of_turns": path.count_turns(),
            "traversability": traversability,
            "risk": risk,
            "unknown_ratio": round(stats["unknown_ratio"], 3),
            "min_obstacle_distance": (
                "inf"
                if stats["min_obstacle_distance"] == float("inf")
                else round(stats["min_obstacle_distance"], 3)
            ),
            "passed_regions": passed_regions,
            "nearby_objects": nearby_objects,
            "semantic_relevance": semantic_relevance,
            "memory_support": memory_support,
            "change_impact": change_impact,
            "final_score": round(max(0.0, min(1.0, final_score)), 3),
            "blocked": traversability == "blocked",
        }

    def _risk_level(self, stats: dict[str, Any], change_impact: dict[str, str]) -> str:
        if stats["traversability"] == "blocked" or change_impact["status"] == "blocked":
            return "high"
        if stats["unknown_ratio"] > 0.25 or change_impact["impact"] == "medium":
            return "medium"
        return "low"

    def _memory_support(self, memories: list[dict[str, Any]]) -> dict[str, Any]:
        positive = 0.0
        failure = 0.0
        best_text = ""
        evidence: list[dict[str, Any]] = []

        for memory in memories:
            similarity = float(memory.get("similarity", 0.0))
            result = memory.get("result", memory.get("type", "prior"))
            if result in {"success", "prior", "semantic_prior"}:
                positive = max(positive, similarity)
                if not best_text:
                    best_text = memory.get("text", "")
            elif result == "failure":
                failure = max(failure, similarity)
            evidence.append(
                {
                    "memory_id": memory.get("memory_id"),
                    "similarity": round(similarity, 3),
                    "result": result,
                    "text": memory.get("text", ""),
                }
            )

        score = max(0.0, min(1.0, positive - 0.5 * failure))
        if not best_text and memories:
            best_text = memories[0].get("text", "")
        return {
            "score": round(score, 3),
            "retrieved_experience": best_text,
            "evidence": evidence,
        }
