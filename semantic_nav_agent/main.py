from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from semantic_nav_agent.agent.llm_decision_agent import LLMDecisionAgent
from semantic_nav_agent.agent.qwen_backend import QwenDecisionBackend
from semantic_nav_agent.maps.occupancy_map import OccupancyMap
from semantic_nav_agent.maps.scene_graph import SceneGraph
from semantic_nav_agent.maps.semantic_map import SemanticMap
from semantic_nav_agent.memory.memory_store import MemoryStore
from semantic_nav_agent.memory.retriever import Retriever
from semantic_nav_agent.planner.candidate_generator import CandidatePathGenerator
from semantic_nav_agent.summarizer.change_analyzer import ChangeAnalyzer
from semantic_nav_agent.summarizer.path_summarizer import PathSummarizer
from semantic_nav_agent.verifier.safety_verifier import SafetyVerifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASK = PROJECT_ROOT / "data" / "tasks" / "mug_task.json"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_path(value: str | Path, base: Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if base is not None and (base / path).exists():
        return (base / path).resolve()
    return (PROJECT_ROOT / path).resolve()


def _build_decision_model(
    backend: str,
    qwen_model: str | None = None,
    qwen_base_url: str | None = None,
    qwen_timeout: float = 60.0,
) -> Any:
    if backend == "heuristic":
        return None
    if backend == "qwen":
        return QwenDecisionBackend(model=qwen_model, base_url=qwen_base_url, timeout=qwen_timeout)
    if backend == "auto":
        try:
            return QwenDecisionBackend(model=qwen_model, base_url=qwen_base_url, timeout=qwen_timeout)
        except Exception:
            return None
    raise ValueError(f"Unsupported decision backend: {backend}")


def run_task(
    task_file: str | Path = DEFAULT_TASK,
    top_k: int = 3,
    decision_backend: str = "heuristic",
    qwen_model: str | None = None,
    qwen_base_url: str | None = None,
    qwen_timeout: float = 60.0,
) -> dict[str, Any]:
    task_path = _resolve_path(task_file)
    task = _load_json(task_path)

    semantic_map = SemanticMap.from_file(_resolve_path(task["semantic_map"], task_path.parent))
    occupancy_map = OccupancyMap.from_file(_resolve_path(task["occupancy_map"], task_path.parent))
    memory_store = MemoryStore.from_file(_resolve_path(task["memory_file"], task_path.parent))

    generator = CandidatePathGenerator(occupancy_map, semantic_map)
    paths = generator.generate(
        current_state=task["current_state"],
        goal=task["goal"],
        num_paths=task.get("num_paths", 5),
        candidate_specs=task.get("candidate_paths"),
    )

    retriever = Retriever(memory_store)
    summarizer = PathSummarizer(semantic_map, occupancy_map)
    change_analyzer = ChangeAnalyzer()

    active_changes = memory_store.active_changes(task.get("active_change_memory_ids"))
    active_changes.extend(task.get("active_changes", []))

    preliminary_summaries = [
        summarizer.summarize(path=path, goal=task["goal"], memories=[], change_impact=None)
        for path in paths
    ]

    retrieved_by_path = {
        summary["path_id"]: retriever.retrieve_for_path(task["goal"], summary, top_k=top_k)
        for summary in preliminary_summaries
    }

    final_summaries: list[dict[str, Any]] = []
    for path in paths:
        change_impact = change_analyzer.analyze(path, active_changes)
        final_summaries.append(
            summarizer.summarize(
                path=path,
                goal=task["goal"],
                memories=retrieved_by_path[path.path_id],
                change_impact=change_impact,
            )
        )

    scene_graph = SceneGraph.from_semantic_map(semantic_map)
    task_subgraph = scene_graph.retrieve_task_subgraph(
        goal=task["goal"],
        path_summaries=final_summaries,
        hops=task.get("subgraph_hops", 2),
    )

    model = _build_decision_model(
        backend=decision_backend,
        qwen_model=qwen_model,
        qwen_base_url=qwen_base_url,
        qwen_timeout=qwen_timeout,
    )
    agent = LLMDecisionAgent(model=model)
    decision = agent.decide(
        goal=task["goal"],
        current_state=task["current_state"],
        path_summaries=final_summaries,
        retrieved_memories=retrieved_by_path,
        task_subgraph=task_subgraph,
    )

    verifier = SafetyVerifier(occupancy_map)
    verification = verifier.verify(decision, final_summaries)
    if not verification["passed"]:
        repaired = verifier.repair(decision, final_summaries)
        decision = repaired["decision"]
        verification = repaired["verification"]

    return {
        "task": {
            "goal": task["goal"],
            "current_state": task["current_state"],
            "task_file": str(task_path),
        },
        "candidate_paths": final_summaries,
        "retrieved_memories": retrieved_by_path,
        "task_subgraph": task_subgraph,
        "decision": decision,
        "decision_backend": decision_backend if model is not None else "heuristic",
        "verification": verification,
    }


def _print_human(result: dict[str, Any]) -> None:
    print(f"Goal: {result['task']['goal']}")
    print()
    print("Candidate paths:")
    for path in result["candidate_paths"]:
        regions = " -> ".join(path["passed_regions"])
        print(
            f"- {path['path_id']}: {regions} "
            f"(score={path['final_score']:.3f}, risk={path['risk']}, change={path['change_impact']['status']})"
        )
    print()
    decision = result["decision"]
    print("Decision:")
    print(f"selected_path: {decision['selected_path']}")
    print(f"fallback_path: {decision.get('fallback_path')}")
    print(f"confidence: {decision['confidence']}")
    print(f"reason: {decision['reason']}")
    print()
    verification = result["verification"]
    print("Verifier:")
    print("passed" if verification["passed"] else "failed")
    print(verification["message"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the RAG-NavAgent offline MVP.")
    parser.add_argument("--task", default=str(DEFAULT_TASK), help="Path to a task JSON file.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of memories to retrieve per path.")
    parser.add_argument(
        "--backend",
        choices=["heuristic", "qwen", "auto"],
        default="heuristic",
        help="Decision backend. Use qwen for DashScope/Qwen API, auto for Qwen when key exists.",
    )
    parser.add_argument("--qwen-model", default=None, help="Qwen model name, for example qwen-plus.")
    parser.add_argument(
        "--qwen-base-url",
        default=None,
        help="DashScope OpenAI-compatible base URL. Defaults to the Beijing endpoint.",
    )
    parser.add_argument("--qwen-timeout", type=float, default=60.0, help="Qwen API timeout in seconds.")
    parser.add_argument("--json", action="store_true", help="Print the full structured result.")
    args = parser.parse_args()

    result = run_task(
        args.task,
        top_k=args.top_k,
        decision_backend=args.backend,
        qwen_model=args.qwen_model,
        qwen_base_url=args.qwen_base_url,
        qwen_timeout=args.qwen_timeout,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        _print_human(result)


if __name__ == "__main__":
    main()
