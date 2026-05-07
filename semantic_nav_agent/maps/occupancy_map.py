from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable

Cell = tuple[int, int]


class OccupancyMap:
    """Simple 2D occupancy grid: 0 free, 1 obstacle, -1 unknown."""

    def __init__(self, data: dict[str, Any]):
        self.grid: list[list[int]] = data["grid"]
        self.resolution: float = float(data.get("resolution", 1.0))
        self.origin: list[float] = data.get("origin", [0.0, 0.0])
        self.height = len(self.grid)
        self.width = len(self.grid[0]) if self.grid else 0

    @classmethod
    def from_file(cls, path: str | Path) -> "OccupancyMap":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls(json.load(f))

    def in_bounds(self, cell: Cell) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def cell_value(self, cell: Cell) -> int:
        if not self.in_bounds(cell):
            return 1
        x, y = cell
        return int(self.grid[y][x])

    def is_free(self, cell: Cell) -> bool:
        return self.cell_value(cell) == 0

    def is_occupied(self, cell: Cell) -> bool:
        return self.cell_value(cell) == 1

    def cell_from_pose(self, pose: list[float] | tuple[float, ...]) -> Cell:
        x = int(round((pose[0] - self.origin[0]) / self.resolution))
        y = int(round((pose[1] - self.origin[1]) / self.resolution))
        return x, y

    def line_cells(self, start: Cell, end: Cell) -> list[Cell]:
        """Bresenham cells between two coordinates."""
        x0, y0 = start
        x1, y1 = end
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        cells: list[Cell] = []
        while True:
            cells.append((x0, y0))
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
        return cells

    def path_cells(self, waypoints: Iterable[Cell]) -> list[Cell]:
        points = list(waypoints)
        if not points:
            return []
        cells = [points[0]]
        for start, end in zip(points, points[1:]):
            segment = self.line_cells(start, end)
            cells.extend(segment[1:])
        return cells

    def obstacle_cells(self) -> list[Cell]:
        cells: list[Cell] = []
        for y, row in enumerate(self.grid):
            for x, value in enumerate(row):
                if value == 1:
                    cells.append((x, y))
        return cells

    def min_obstacle_distance(self, cells: Iterable[Cell]) -> float:
        obstacles = self.obstacle_cells()
        if not obstacles:
            return math.inf
        min_distance = math.inf
        for cell in cells:
            for obstacle in obstacles:
                min_distance = min(min_distance, math.dist(cell, obstacle))
        return min_distance

    def path_stats(self, waypoints: list[Cell]) -> dict[str, Any]:
        cells = self.path_cells(waypoints)
        if not cells:
            return {
                "traversability": "blocked",
                "unknown_ratio": 1.0,
                "occupied_cells": 0,
                "min_obstacle_distance": 0.0,
            }

        occupied = sum(1 for cell in cells if self.cell_value(cell) == 1)
        unknown = sum(1 for cell in cells if self.cell_value(cell) == -1)
        return {
            "traversability": "blocked" if occupied else "free",
            "unknown_ratio": unknown / len(cells),
            "occupied_cells": occupied,
            "sampled_cells": len(cells),
            "min_obstacle_distance": self.min_obstacle_distance(cells),
        }
