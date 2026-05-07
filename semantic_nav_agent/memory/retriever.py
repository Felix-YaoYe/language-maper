from __future__ import annotations

import re
from typing import Any

from semantic_nav_agent.memory.memory_store import MemoryStore


TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def tokenize(value: Any) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        text = " ".join(str(item) for item in value)
    else:
        text = str(value)
    return {token.lower() for token in TOKEN_RE.findall(text)}


class Retriever:
    """Lightweight lexical RAG retriever.

    This is intentionally dependency-free for the MVP. The interface can be
    replaced by vector search without changing downstream modules.
    """

    def __init__(self, memory_store: MemoryStore):
        self.memory_store = memory_store

    def build_query(self, goal: str, path_summary: dict[str, Any]) -> str:
        regions = " ".join(path_summary.get("passed_regions", []))
        objects = " ".join(path_summary.get("nearby_objects", []))
        return (
            f"Goal: {goal}. Candidate path passes through {regions}. "
            f"Nearby objects: {objects}. Find similar successful or failed experiences."
        )

    def retrieve_for_path(
        self,
        goal: str,
        path_summary: dict[str, Any],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        query_tokens = tokenize(self.build_query(goal, path_summary))
        path_regions = set(path_summary.get("passed_regions", []))
        path_objects = set(path_summary.get("nearby_objects", []))

        scored: list[tuple[float, dict[str, Any]]] = []
        for memory in self.memory_store.memories:
            if memory.get("type") == "change" and not memory.get("active", False):
                continue
            score = self._score_memory(memory, goal, query_tokens, path_regions, path_objects)
            if score > 0:
                scored.append((score, memory))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, memory in scored[:top_k]:
            result = {
                "memory_id": memory.get("memory_id"),
                "type": memory.get("type"),
                "similarity": round(score, 3),
                "result": memory.get("result", "prior" if memory.get("type") == "semantic_prior" else None),
                "text": memory.get("text", ""),
            }
            results.append(result)
        return results

    def _score_memory(
        self,
        memory: dict[str, Any],
        goal: str,
        query_tokens: set[str],
        path_regions: set[str],
        path_objects: set[str],
    ) -> float:
        score = 0.0
        memory_goal = memory.get("goal", memory.get("target"))
        if memory_goal == goal:
            score += 0.35

        memory_regions = set(memory.get("passed_regions", []))
        memory_objects = set(memory.get("observed_objects", []))
        region_overlap = len(memory_regions.intersection(path_regions))
        object_overlap = len(memory_objects.intersection(path_objects))
        score += min(0.25, 0.08 * region_overlap)
        score += min(0.25, 0.08 * object_overlap)

        text_tokens = tokenize(memory.get("text", "")) | tokenize(memory.get("trajectory_summary", ""))
        if text_tokens:
            jaccard = len(query_tokens.intersection(text_tokens)) / len(query_tokens.union(text_tokens))
            score += 0.25 * jaccard

        if memory.get("type") == "semantic_prior" and memory_goal == goal:
            score += 0.1
        if memory.get("result") == "failure":
            score += 0.02

        return min(1.0, score)
