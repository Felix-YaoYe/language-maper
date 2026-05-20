from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from semantic_nav_agent.vision.photo_parser import PROJECT_ROOT, resolve_path


DEFAULT_MAP = PROJECT_ROOT / "data" / "observation_maps" / "实验室.candidate_map.json"

SEMANTIC_PRIORS = {
    "mug": {
        "related_objects": ["desk", "table", "counter"],
        "related_regions": ["cubicle_area", "workspace", "desk_area"],
        "reason": "Mugs are often placed on desks, tables, or counters.",
    },
    "cup": {
        "related_objects": ["desk", "table", "counter"],
        "related_regions": ["cubicle_area", "workspace", "desk_area"],
        "reason": "Cups are often placed on desks, tables, or counters.",
    },
    "laptop": {
        "related_objects": ["desk"],
        "related_regions": ["cubicle_area", "workspace"],
        "reason": "Laptops are usually found on desks or workstations.",
    },
    "keyboard": {
        "related_objects": ["desk"],
        "related_regions": ["cubicle_area", "workspace"],
        "reason": "Keyboards are usually found on desks or workstations.",
    },
    "book": {
        "related_objects": ["desk", "shelf", "table"],
        "related_regions": ["cubicle_area", "workspace"],
        "reason": "Books are commonly found on desks, shelves, or tables.",
    },
    "exit": {
        "related_objects": ["door"],
        "related_regions": ["background_area"],
        "reason": "Exits are commonly associated with doors.",
    },
}


def load_candidate_map(path: str | Path = DEFAULT_MAP) -> dict[str, Any]:
    with resolve_path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def run_visual_nav_demo(goal: str, map_path: str | Path = DEFAULT_MAP) -> dict[str, Any]:
    graph = load_candidate_map(map_path)
    paths = build_demo_paths(graph)
    object_candidates = [node for node in graph["nodes"] if node.get("type") == "object_candidate"]
    edges = graph.get("edges", [])

    path_summaries = [
        summarize_path(path, goal=goal, object_candidates=object_candidates, edges=edges)
        for path in paths
    ]
    ranked = sorted(path_summaries, key=lambda item: item["score"], reverse=True)
    selected = ranked[0]
    fallback = next((item for item in ranked[1:] if item["risk"] != "high"), ranked[1] if len(ranked) > 1 else selected)
    action_plan = build_action_plan(selected)
    safety_note = build_safety_note(selected)

    return {
        "goal": goal,
        "source_map": str(resolve_path(map_path)),
        "scene": _scene_summary(graph),
        "visual_candidates": object_candidates,
        "candidate_paths": path_summaries,
        "selected_path": selected["path_id"],
        "selected_region": selected["target_region"],
        "fallback_path": fallback["path_id"] if fallback else None,
        "action_plan": action_plan,
        "safety_note": safety_note,
        "reason": build_reason(goal, selected),
        "notes": [
            "This demo uses no geometry. It ranks candidate regions using soft visual semantic evidence.",
            "The action plan is a coarse visual direction suggestion, not verified robot control.",
        ],
    }


def list_targets(map_path: str | Path = DEFAULT_MAP) -> dict[str, list[str]]:
    graph = load_candidate_map(map_path)
    paths = build_demo_paths(graph)
    region_targets = sorted(
        {
            node["id"]
            for node in graph["nodes"]
            if node.get("type") == "region_candidate"
        }
        | {path["target_region"] for path in paths}
    )
    object_targets = sorted(
        {
            node.get("class")
            for node in graph["nodes"]
            if node.get("type") == "object_candidate" and node.get("class")
        }
    )
    object_ids = sorted(
        {
            node.get("id")
            for node in graph["nodes"]
            if node.get("type") == "object_candidate" and node.get("id")
        }
    )
    return {
        "region_targets": region_targets,
        "object_targets": object_targets,
        "object_candidate_ids": object_ids,
    }


def build_demo_paths(graph: dict[str, Any]) -> list[dict[str, Any]]:
    regions = [node for node in graph["nodes"] if node.get("type") == "region_candidate"]
    region_ids = [region["id"] for region in regions]
    paths = []
    if "cubicle_area" in region_ids:
        paths.append(
            {
                "path_id": "path_A",
                "path_type": "visual_semantic_region",
                "target_region": "cubicle_area",
                "description": "Move toward the cubicle/workstation area.",
                "image_region_focus": ["front_left", "front_right"],
            }
        )
    if "background_area" in region_ids:
        paths.append(
            {
                "path_id": "path_B",
                "path_type": "visual_semantic_region",
                "target_region": "background_area",
                "description": "Move toward the back area of the room.",
                "image_region_focus": ["back_left", "back_center", "back_right"],
            }
        )
    paths.append(
        {
            "path_id": "path_C",
            "path_type": "visual_frontier_probe",
            "target_region": "front_right_area",
            "description": "Inspect the visible front-right local area.",
            "image_region_focus": ["front_right"],
        }
    )
    return paths


def summarize_path(
    path: dict[str, Any],
    goal: str,
    object_candidates: list[dict[str, Any]],
    edges: list[dict[str, Any]],
) -> dict[str, Any]:
    goal_norm = goal.strip().lower()
    target_region = path["target_region"]
    focus = set(path["image_region_focus"])
    region_objects = [
        obj
        for obj in object_candidates
        if obj.get("region_hint") == target_region or obj.get("image_region") in focus
    ]
    direct_matches = [
        obj
        for obj in region_objects
        if goal_norm in {obj.get("class", "").lower(), obj.get("original_class", "").lower(), obj.get("id", "").lower()}
    ]
    semantic_prior = semantic_prior_for_goal(goal_norm)
    prior_matches = semantic_prior_matches(semantic_prior, target_region, region_objects)
    related_edges = [
        edge
        for edge in edges
        if edge.get("source") in {obj["id"] for obj in region_objects}
        or edge.get("target") in {obj["id"] for obj in region_objects}
    ]
    risks = [
        edge
        for edge in related_edges
        if edge.get("relation") == "potential_risk"
        or any(obj.get("class") in {"box", "obstacle"} for obj in region_objects)
    ]

    semantic_score = 0.0
    if direct_matches:
        semantic_score += max(float(obj.get("confidence", 0.5)) for obj in direct_matches)
        semantic_score += 0.2 * max(float(obj.get("navigation_value", 0.0)) for obj in direct_matches)
    elif prior_matches:
        semantic_score += 0.45
        semantic_score += 0.12 * len(prior_matches["related_object_matches"])
        semantic_score += 0.18 if prior_matches["region_match"] else 0.0
    else:
        semantic_score += 0.12 * len(region_objects)
    if target_region == "background_area" and goal_norm in {"door", "exit", "box"}:
        semantic_score += 0.25
    if target_region == "cubicle_area" and goal_norm in {"desk", "chair", "chair_like", "partition", "workspace"}:
        semantic_score += 0.25

    risk_penalty = 0.08 * len(risks)
    score = max(0.0, min(1.0, semantic_score - risk_penalty))
    return {
        "path_id": path["path_id"],
        "path_type": path["path_type"],
        "target_region": target_region,
        "description": path["description"],
        "image_region_focus": path["image_region_focus"],
        "nearby_objects": [
            {
                "id": obj["id"],
                "class": obj["class"],
                "image_region": obj["image_region"],
                "confidence": obj["confidence"],
                "navigation_value": obj["navigation_value"],
            }
            for obj in region_objects
        ],
        "target_image_region": _target_image_region(direct_matches, region_objects, path),
        "direct_goal_matches": [obj["id"] for obj in direct_matches],
        "direct_visual_match": bool(direct_matches),
        "semantic_prior_evidence": prior_matches,
        "supporting_relations": [
            {
                "source": edge.get("source"),
                "relation": edge.get("relation"),
                "target": edge.get("target"),
                "confidence": edge.get("confidence"),
                "risk": edge.get("risk"),
            }
            for edge in related_edges
        ],
        "risk": "medium" if risks else "low",
        "risk_evidence": risks,
        "score": round(score, 3),
    }


def build_action_plan(selected: dict[str, Any]) -> list[dict[str, Any]]:
    image_region = selected.get("target_image_region", "middle_center")
    action = ACTION_BY_IMAGE_REGION.get(image_region, ACTION_BY_IMAGE_REGION["middle_center"])
    plan: list[dict[str, Any]] = []
    turn = action.get("turn")
    if turn:
        plan.append({"action": turn["action"], "angle_deg": turn["angle_deg"]})
    move = action.get("move")
    if move:
        plan.append({"action": "move_forward", "distance": move})
    if not plan:
        plan.append({"action": "stop", "reason": f"{image_region} is not navigable from a single image."})
    return plan


ACTION_BY_IMAGE_REGION = {
    "front_left": {"turn": {"action": "turn_left", "angle_deg": 25}, "move": "short"},
    "front_center": {"move": "short"},
    "front_right": {"turn": {"action": "turn_right", "angle_deg": 25}, "move": "short"},
    "middle_left": {"turn": {"action": "turn_left", "angle_deg": 35}, "move": "short"},
    "middle_center": {"move": "short"},
    "middle_right": {"turn": {"action": "turn_right", "angle_deg": 35}, "move": "short"},
    "back_left": {"turn": {"action": "turn_left", "angle_deg": 20}, "move": "medium"},
    "back_center": {"move": "medium"},
    "back_right": {"turn": {"action": "turn_right", "angle_deg": 20}, "move": "medium"},
    "upper_center": {},
}


def build_safety_note(selected: dict[str, Any]) -> str | None:
    if selected["risk"] == "low":
        return None
    risk_targets = []
    for edge in selected.get("risk_evidence", []):
        if edge.get("relation") == "potential_risk":
            risk_targets.append(edge.get("source"))
        elif edge.get("risk"):
            risk_targets.append(edge.get("source"))
    risk_targets = sorted({item for item in risk_targets if item})
    if risk_targets:
        return f"Potential risk near selected region: {', '.join(risk_targets)}. Approach cautiously."
    return "Potential obstacle evidence exists in the selected visual region. Approach cautiously."


def _target_image_region(
    direct_matches: list[dict[str, Any]],
    region_objects: list[dict[str, Any]],
    path: dict[str, Any],
) -> str:
    if direct_matches:
        best = max(
            direct_matches,
            key=lambda obj: float(obj.get("confidence", 0.0)) + float(obj.get("navigation_value", 0.0)),
        )
        return best.get("image_region", "middle_center")
    if region_objects:
        best = max(
            region_objects,
            key=lambda obj: float(obj.get("navigation_value", 0.0)) + 0.1 * float(obj.get("confidence", 0.0)),
        )
        return best.get("image_region", "middle_center")
    focus = path.get("image_region_focus", [])
    return focus[0] if focus else "middle_center"


def build_reason(goal: str, selected: dict[str, Any]) -> str:
    matches = selected["direct_goal_matches"]
    objects = selected["nearby_objects"]
    risk = selected["risk"]
    if matches:
        matched_text = ", ".join(matches)
        base = (
            f"The goal is {goal}. {selected['path_id']} targets {selected['target_region']}, "
            f"where the visual semantic graph contains direct candidate match(es): {matched_text}."
        )
    elif selected.get("semantic_prior_evidence"):
        evidence = selected["semantic_prior_evidence"]
        object_matches = ", ".join(evidence["related_object_matches"]) or "none"
        base = (
            f"No direct visual match for {goal} was observed. {selected['path_id']} targets "
            f"{selected['target_region']} because semantic prior evidence links {goal} to this region. "
            f"Related observed support: {object_matches}. {evidence['reason']}"
        )
    else:
        classes = sorted({obj["class"] for obj in objects})
        base = (
            f"The goal is {goal}. {selected['path_id']} targets {selected['target_region']}, "
            f"which has the strongest nearby semantic evidence among the candidates: {', '.join(classes) or 'none'}."
        )
    if risk != "low":
        base += " The selected region has a potential risk marker, so it should be approached cautiously."
    return base


def semantic_prior_for_goal(goal: str) -> dict[str, Any] | None:
    return SEMANTIC_PRIORS.get(goal)


def semantic_prior_matches(
    prior: dict[str, Any] | None,
    target_region: str,
    region_objects: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if not prior:
        return None
    related_objects = set(prior.get("related_objects", []))
    related_regions = set(prior.get("related_regions", []))
    object_matches = [
        obj["id"]
        for obj in region_objects
        if obj.get("class") in related_objects or obj.get("original_class") in related_objects
    ]
    region_match = target_region in related_regions
    if not object_matches and not region_match:
        return None
    return {
        "related_object_matches": object_matches,
        "region_match": region_match,
        "reason": prior.get("reason", ""),
    }


def _scene_summary(graph: dict[str, Any]) -> dict[str, Any]:
    viewpoint = next((node for node in graph["nodes"] if node.get("type") == "visual_observation"), {})
    return {
        "scene_type": viewpoint.get("scene_type", "unknown"),
        "summary": viewpoint.get("summary", ""),
        "association_mode": graph.get("association_mode"),
    }


def print_human(result: dict[str, Any]) -> None:
    print(f"Goal: {result['goal']}")
    print(f"Scene: {result['scene']['scene_type']}")
    if result["scene"]["summary"]:
        print(f"Scene summary: {result['scene']['summary']}")
    print()
    print("Visual candidates:")
    for obj in result["visual_candidates"]:
        print(
            f"- {obj['id']}: class={obj['class']}, region_hint={obj.get('region_hint')}, "
            f"image_region={obj.get('image_region')}, confidence={obj.get('confidence')}"
        )
    print()
    print("Candidate paths:")
    for path in result["candidate_paths"]:
        nearby = ", ".join(f"{item['id']}:{item['class']}" for item in path["nearby_objects"])
        print(
            f"- {path['path_id']} -> {path['target_region']} "
            f"(score={path['score']}, risk={path['risk']})"
        )
        print(f"  evidence: {nearby or 'none'}")
    print()
    print("Selected path:")
    print(result["selected_path"])
    print()
    print("Suggested action:")
    for step in result["action_plan"]:
        if "angle_deg" in step:
            print(f"- {step['action']} {step['angle_deg']} deg")
        elif "distance" in step:
            print(f"- {step['action']} {step['distance']}")
        else:
            print(f"- {step['action']}: {step.get('reason', '')}")
    if result.get("safety_note"):
        print(f"Safety note: {result['safety_note']}")
    print()
    print("Reason:")
    print(result["reason"])


def print_targets(targets: dict[str, list[str]]) -> None:
    print("Available region targets:")
    for item in targets["region_targets"]:
        print(f"- {item}")
    print()
    print("Available object targets:")
    for item in targets["object_targets"]:
        print(f"- {item}")
    print()
    print("Available object candidate ids:")
    for item in targets["object_candidate_ids"]:
        print(f"- {item}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a no-geometry visual semantic navigation demo.")
    parser.add_argument("--goal", default="door", help="Target object class, e.g. door, desk, box.")
    parser.add_argument("--map", default=str(DEFAULT_MAP), help="Candidate semantic graph JSON.")
    parser.add_argument("--list-targets", action="store_true", help="List available region and object targets.")
    parser.add_argument("--json", action="store_true", help="Print full JSON result.")
    args = parser.parse_args()

    if args.list_targets:
        targets = list_targets(args.map)
        if args.json:
            print(json.dumps(targets, ensure_ascii=False, indent=2))
        else:
            print_targets(targets)
        return

    result = run_visual_nav_demo(goal=args.goal, map_path=args.map)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_human(result)


if __name__ == "__main__":
    main()
