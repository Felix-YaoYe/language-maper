from __future__ import annotations

from typing import Any

from semantic_nav_agent.maps.semantic_map import SemanticMap


DEFAULT_PRIORS: dict[str, dict[str, list[str]]] = {
    "mug": {
        "regions": ["kitchen", "dining_area"],
        "objects": ["counter", "sink", "cabinet", "table", "dining_table"],
    },
    "chair": {
        "regions": ["dining_area", "living_room", "bedroom"],
        "objects": ["table", "desk", "dining_table"],
    },
    "bed": {
        "regions": ["bedroom"],
        "objects": ["wardrobe", "nightstand"],
    },
    "bottle": {
        "regions": ["kitchen", "dining_area", "living_room"],
        "objects": ["counter", "table", "sink", "sofa"],
    },
}


class SemanticScorer:
    def __init__(self, semantic_map: SemanticMap):
        self.semantic_map = semantic_map

    def score(
        self,
        goal: str,
        passed_regions: list[str],
        nearby_objects: list[str],
    ) -> dict[str, Any]:
        map_regions = self.semantic_map.get_target_related_regions(goal)
        map_objects = self.semantic_map.get_target_related_objects(goal)
        fallback = DEFAULT_PRIORS.get(goal, {"regions": [], "objects": []})
        target_regions = set(map_regions or fallback["regions"])
        target_objects = set(map_objects or fallback["objects"])

        region_hits = sorted(target_regions.intersection(passed_regions))
        object_hits = sorted(target_objects.intersection(nearby_objects))

        region_score = len(region_hits) / max(len(target_regions), 1)
        object_score = len(object_hits) / max(len(target_objects), 1)
        direct_hit = 1.0 if goal in nearby_objects else 0.0
        score = min(1.0, 0.05 + 0.45 * region_score + 0.45 * object_score + 0.05 * direct_hit)

        if region_hits or object_hits:
            evidence = []
            if region_hits:
                evidence.append(f"regions {', '.join(region_hits)}")
            if object_hits:
                evidence.append(f"objects {', '.join(object_hits)}")
            reason = f"{goal} is semantically supported by " + " and ".join(evidence) + "."
        else:
            reason = f"No strong semantic association between {goal} and this path was found."

        return {
            "score": round(score, 3),
            "reason": reason,
            "matched_regions": region_hits,
            "matched_objects": object_hits,
        }
