from __future__ import annotations

import heapq
import math

from semantic_nav_agent.maps.occupancy_map import Cell, OccupancyMap


class AStarPlanner:
    def __init__(self, occupancy_map: OccupancyMap):
        self.occupancy_map = occupancy_map

    def plan(self, start: Cell, goal: Cell) -> list[Cell]:
        if not self.occupancy_map.is_free(start) or not self.occupancy_map.is_free(goal):
            return []

        frontier: list[tuple[float, Cell]] = [(0.0, start)]
        came_from: dict[Cell, Cell | None] = {start: None}
        cost_so_far: dict[Cell, float] = {start: 0.0}

        while frontier:
            _, current = heapq.heappop(frontier)
            if current == goal:
                break

            for nxt in self._neighbors(current):
                new_cost = cost_so_far[current] + 1.0
                if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                    cost_so_far[nxt] = new_cost
                    priority = new_cost + math.dist(nxt, goal)
                    heapq.heappush(frontier, (priority, nxt))
                    came_from[nxt] = current

        if goal not in came_from:
            return []

        path = [goal]
        current = goal
        while came_from[current] is not None:
            current = came_from[current]  # type: ignore[assignment]
            path.append(current)
        path.reverse()
        return path

    def _neighbors(self, cell: Cell) -> list[Cell]:
        x, y = cell
        candidates = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [item for item in candidates if self.occupancy_map.is_free(item)]
