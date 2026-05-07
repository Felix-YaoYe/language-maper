from __future__ import annotations

from collections import deque
from typing import Any

from semantic_nav_agent.maps.semantic_map import SemanticMap


class SceneGraph:
    """Task-level relation graph used for compact LLM context."""

    def __init__(self, nodes: list[dict[str, str]], edges: list[dict[str, str]]):
        self.nodes = nodes
        self.edges = edges

    @classmethod
    def from_semantic_map(cls, semantic_map: SemanticMap) -> "SceneGraph":
        nodes: dict[str, dict[str, str]] = {}
        edges: list[dict[str, str]] = []

        for region in semantic_map.regions:
            nodes[region] = {"id": region, "type": "room", "label": region}

        for item in semantic_map.objects:
            label = item["class"]
            nodes.setdefault(label, {"id": label, "type": "object_class", "label": label})
            edges.append({"source": item["region"], "relation": "contains", "target": label})

        for left, right in semantic_map.connectivity:
            edges.append({"source": left, "relation": "connected_to", "target": right})
            edges.append({"source": right, "relation": "connected_to", "target": left})

        for relation in semantic_map.scene_relations:
            nodes.setdefault(
                relation["source"],
                {"id": relation["source"], "type": "concept", "label": relation["source"]},
            )
            nodes.setdefault(
                relation["target"],
                {"id": relation["target"], "type": "concept", "label": relation["target"]},
            )
            edges.append(
                {
                    "source": relation["source"],
                    "relation": relation["relation"],
                    "target": relation["target"],
                }
            )

        return cls(list(nodes.values()), edges)

    def retrieve_task_subgraph(
        self,
        goal: str,
        path_summaries: list[dict[str, Any]],
        hops: int = 2,
    ) -> dict[str, Any]:
        seeds = {goal}
        for summary in path_summaries:
            seeds.update(summary.get("passed_regions", []))
            seeds.update(summary.get("nearby_objects", []))

        adjacency: dict[str, set[str]] = {}
        for edge in self.edges:
            adjacency.setdefault(edge["source"], set()).add(edge["target"])
            adjacency.setdefault(edge["target"], set()).add(edge["source"])

        selected = set(seeds)
        queue: deque[tuple[str, int]] = deque((seed, 0) for seed in seeds)
        while queue:
            node, depth = queue.popleft()
            if depth >= hops:
                continue
            for nxt in adjacency.get(node, set()):
                if nxt in selected:
                    continue
                selected.add(nxt)
                queue.append((nxt, depth + 1))

        nodes = [node for node in self.nodes if node["id"] in selected]
        edges = [
            edge
            for edge in self.edges
            if edge["source"] in selected and edge["target"] in selected
        ]
        return {"nodes": nodes, "edges": edges}
