from __future__ import annotations

from typing import Any, Callable

from semantic_nav_agent.agent.output_parser import OutputParser
from semantic_nav_agent.agent.prompt_builder import PromptBuilder


ModelCallable = Callable[[str], str | dict[str, Any]]


class LLMDecisionAgent:
    """Constrained path decision agent.

    The default backend is a deterministic local ranker so the MVP is runnable
    offline. Pass a model callable later to route the same prompt to an LLM.
    """

    def __init__(self, model: ModelCallable | None = None):
        self.prompt_builder = PromptBuilder()
        self.parser = OutputParser()
        self.model = model

    def decide(
        self,
        goal: str,
        current_state: dict[str, Any],
        path_summaries: list[dict[str, Any]],
        retrieved_memories: dict[str, list[dict[str, Any]]],
        task_subgraph: dict[str, Any],
    ) -> dict[str, Any]:
        prompt = self.prompt_builder.build(
            goal=goal,
            current_state=current_state,
            path_summaries=path_summaries,
            retrieved_memories=retrieved_memories,
            task_subgraph=task_subgraph,
        )
        if self.model is not None:
            return self.parser.parse_json(self.model(prompt))
        return self._heuristic_decision(goal, current_state, path_summaries)

    def _heuristic_decision(
        self,
        goal: str,
        current_state: dict[str, Any],
        path_summaries: list[dict[str, Any]],
    ) -> dict[str, Any]:
        failed_regions = set(current_state.get("failed_regions", []))
        ranked = []
        for summary in path_summaries:
            safe = (
                summary["traversability"] == "free"
                and summary["risk"] != "high"
                and not summary.get("blocked", False)
                and summary["change_impact"]["status"] != "blocked"
            )
            score = float(summary["final_score"])
            if failed_regions.intersection(summary.get("passed_regions", [])):
                score -= 0.2
            if not safe:
                score -= 10.0
            ranked.append((score, safe, summary))

        ranked.sort(key=lambda item: item[0], reverse=True)
        selected = ranked[0][2]
        fallback = next((item[2] for item in ranked[1:] if item[1]), ranked[1][2] if len(ranked) > 1 else selected)

        margin = ranked[0][0] - ranked[1][0] if len(ranked) > 1 else 0.2
        confidence = max(0.55, min(0.95, 0.65 + margin))
        rejected_paths = [
            {"path_id": summary["path_id"], "reason": self._rejection_reason(summary, goal)}
            for _, _, summary in ranked
            if summary["path_id"] != selected["path_id"]
        ]

        return {
            "selected_path": selected["path_id"],
            "selected_waypoint": selected["selected_waypoint"],
            "decision": "explore",
            "reason": self._selection_reason(selected, goal),
            "confidence": round(confidence, 3),
            "fallback_path": fallback["path_id"] if fallback else None,
            "rejected_paths": rejected_paths,
        }

    def _selection_reason(self, summary: dict[str, Any], goal: str) -> str:
        semantic = summary["semantic_relevance"]
        memory = summary["memory_support"]
        change = summary["change_impact"]
        parts = [
            f"{summary['path_id']} is traversable with {summary['risk']} risk",
            f"ends at {summary['end']}",
            semantic["reason"],
        ]
        if memory["retrieved_experience"]:
            parts.append(f"Retrieved memory supports this choice: {memory['retrieved_experience']}")
        if change["status"] != "no_blocking_change":
            parts.append(change["description"])
        return " ".join(parts)

    def _rejection_reason(self, summary: dict[str, Any], goal: str) -> str:
        if summary["change_impact"]["status"] == "blocked":
            return summary["change_impact"]["description"]
        if summary["traversability"] != "free":
            return "The path is not traversable."
        if summary["risk"] == "high":
            return "The path has high navigation risk."
        if summary["semantic_relevance"]["score"] < 0.25:
            return f"It has low semantic relevance to {goal}."
        return "It scored lower after semantic, memory, geometry, and risk ranking."
