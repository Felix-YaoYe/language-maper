from __future__ import annotations

from typing import Any

from semantic_nav_agent.maps.occupancy_map import OccupancyMap
from semantic_nav_agent.maps.semantic_map import SemanticMap
from semantic_nav_agent.planner.astar import AStarPlanner
from semantic_nav_agent.planner.path_utils import CandidatePath


class CandidatePathGenerator:
    """Generate bounded candidate paths for the decision agent."""

    def __init__(self, occupancy_map: OccupancyMap, semantic_map: SemanticMap):
        self.occupancy_map = occupancy_map
        self.semantic_map = semantic_map
        self.astar = AStarPlanner(occupancy_map)

    def generate(
        self,
        current_state: dict[str, Any],
        goal: str,
        num_paths: int = 5,
        candidate_specs: list[dict[str, Any]] | None = None,
    ) -> list[CandidatePath]:
        specs = candidate_specs
        if specs is None:
            specs = self.semantic_map.get_candidate_goal_specs(goal, current_state["location"])

        paths: list[CandidatePath] = []
        for index, spec in enumerate(specs[:num_paths]):
            enriched = dict(spec)
            enriched.setdefault("path_id", f"path_{chr(ord('A') + index)}")
            enriched.setdefault("start", current_state["location"])
            enriched.setdefault(
                "region_sequence",
                self.semantic_map.shortest_region_path(current_state["location"], enriched["end"]),
            )

            if not enriched.get("waypoints"):
                start_cell = self.occupancy_map.cell_from_pose(current_state["pose"])
                goal_cell = tuple(enriched.get("waypoint", []))
                if len(goal_cell) == 2:
                    enriched["waypoints"] = self.astar.plan(start_cell, (int(goal_cell[0]), int(goal_cell[1])))

            path = CandidatePath.from_dict(enriched)
            if path.waypoints:
                paths.append(path)
        return paths
