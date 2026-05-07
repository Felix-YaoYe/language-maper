from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any


class SemanticMap:
    """High-level semantic/topological map used by the decision stack."""

    def __init__(self, data: dict[str, Any]):
        self.data = data
        self.regions: list[str] = data.get("regions", [])
        self.objects: list[dict[str, Any]] = data.get("objects", [])
        self.connectivity: list[list[str]] = data.get("connectivity", [])
        self.goal_priors: dict[str, Any] = data.get("goal_priors", {})
        self.scene_relations: list[dict[str, str]] = data.get("scene_relations", [])
        self.candidate_goals: list[dict[str, Any]] = data.get("candidate_goals", [])

    @classmethod
    def from_file(cls, path: str | Path) -> "SemanticMap":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls(json.load(f))

    def get_objects_in_regions(self, regions: list[str]) -> list[str]:
        region_set = set(regions)
        classes: list[str] = []
        for item in self.objects:
            if item.get("region") in region_set and item.get("class") not in classes:
                classes.append(item["class"])
        return classes

    def get_nearby_objects(self, path: Any) -> list[str]:
        return self.get_objects_in_regions(getattr(path, "region_sequence", []))

    def get_target_related_regions(self, goal: str) -> list[str]:
        prior = self.goal_priors.get(goal, {})
        return list(prior.get("regions", []))

    def get_target_related_objects(self, goal: str) -> list[str]:
        prior = self.goal_priors.get(goal, {})
        return list(prior.get("objects", []))

    def shortest_region_path(self, start: str, end: str) -> list[str]:
        if start == end:
            return [start]

        graph: dict[str, set[str]] = {region: set() for region in self.regions}
        for left, right in self.connectivity:
            graph.setdefault(left, set()).add(right)
            graph.setdefault(right, set()).add(left)

        queue: deque[tuple[str, list[str]]] = deque([(start, [start])])
        seen = {start}
        while queue:
            node, path = queue.popleft()
            for nxt in graph.get(node, set()):
                if nxt in seen:
                    continue
                if nxt == end:
                    return path + [nxt]
                seen.add(nxt)
                queue.append((nxt, path + [nxt]))
        return [start, end]

    def get_candidate_goal_specs(self, goal: str, current_location: str) -> list[dict[str, Any]]:
        target_regions = set(self.get_target_related_regions(goal))

        def priority(spec: dict[str, Any]) -> tuple[int, str]:
            region = spec.get("region", "")
            return (0 if region in target_regions else 1, spec.get("id", ""))

        specs = sorted(self.candidate_goals, key=priority)
        for spec in specs:
            spec.setdefault("region_sequence", self.shortest_region_path(current_location, spec["region"]))
        return specs
