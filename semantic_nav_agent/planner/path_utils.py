from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

Cell = tuple[int, int]


@dataclass
class CandidatePath:
    path_id: str
    path_type: str
    waypoints: list[Cell]
    start: str
    end: str
    region_sequence: list[str]
    source: str = "task"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> float:
        if len(self.waypoints) < 2:
            return 0.0
        return sum(math.dist(a, b) for a, b in zip(self.waypoints, self.waypoints[1:]))

    @property
    def selected_waypoint(self) -> list[float]:
        if not self.waypoints:
            return []
        x, y = self.waypoints[-1]
        return [float(x), float(y)]

    @classmethod
    def from_dict(cls, item: dict[str, Any]) -> "CandidatePath":
        waypoints = [tuple(point[:2]) for point in item.get("waypoints", [])]
        return cls(
            path_id=item["path_id"],
            path_type=item.get("path_type", "candidate"),
            waypoints=[(int(x), int(y)) for x, y in waypoints],
            start=item.get("start", ""),
            end=item["end"],
            region_sequence=list(item.get("region_sequence", [])),
            source=item.get("source", "task"),
            metadata={k: v for k, v in item.items() if k not in {
                "path_id",
                "path_type",
                "waypoints",
                "start",
                "end",
                "region_sequence",
                "source",
            }},
        )

    def count_turns(self) -> int:
        if len(self.waypoints) < 3:
            return 0
        turns = 0
        previous = None
        for a, b in zip(self.waypoints, self.waypoints[1:]):
            direction = (b[0] - a[0], b[1] - a[1])
            norm = math.hypot(direction[0], direction[1])
            if norm == 0:
                continue
            normalized = (round(direction[0] / norm, 3), round(direction[1] / norm, 3))
            if previous is not None and normalized != previous:
                turns += 1
            previous = normalized
        return turns
