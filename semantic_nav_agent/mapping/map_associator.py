from __future__ import annotations

from typing import Any


def build_candidate_semantic_graph(normalized: dict[str, Any]) -> dict[str, Any]:
    viewpoint = normalized["viewpoint"]
    nodes: list[dict[str, Any]] = [
        {
            "id": viewpoint["id"],
            "type": "visual_observation",
            "scene_type": viewpoint["scene_type"],
            "summary": viewpoint["summary"],
            "pose": viewpoint["pose"],
            "region": viewpoint["region"],
        }
    ]
    edges: list[dict[str, Any]] = []

    for region in normalized.get("regions", []):
        nodes.append(
            {
                "id": region["id"],
                "type": "region_candidate",
                "label": region.get("label", region["id"]),
                "description": region.get("description", ""),
                "status": "unconfirmed",
                "source": normalized["source_document"],
            }
        )
        edges.append(
            {
                "source": viewpoint["id"],
                "relation": "observes",
                "target": region["id"],
                "confidence": 0.6,
                "source_type": "vlm_observation",
            }
        )

    source_id_to_candidate_id: dict[str, str] = {}
    for observation in normalized.get("observations", []):
        candidate_id = _candidate_id(observation)
        source_id_to_candidate_id[observation["source_object_id"]] = candidate_id
        nodes.append(
            {
                "id": candidate_id,
                "type": "object_candidate",
                "class": observation["class"],
                "original_class": observation["original_class"],
                "attributes": observation["attributes"],
                "image_region": observation["image_region"],
                "location_text": observation["location_text"],
                "region_hint": observation["region_hint"],
                "confidence": observation["confidence"],
                "navigation_value": observation["navigation_value"],
                "position": None,
                "position_confidence": 0.0,
                "status": "unconfirmed",
                "source_observation": observation["obs_id"],
            }
        )
        edges.append(
            {
                "source": viewpoint["id"],
                "relation": "observed_from",
                "target": candidate_id,
                "confidence": observation["confidence"],
                "source_type": "vlm_observation",
            }
        )
        if observation["region_hint"]:
            edges.append(
                {
                    "source": observation["region_hint"],
                    "relation": "likely_contains",
                    "target": candidate_id,
                    "confidence": min(0.75, observation["confidence"]),
                    "source_type": "vlm_observation",
                }
            )

    for relation in normalized.get("relations", []):
        source = source_id_to_candidate_id.get(relation["source"], relation["source"])
        target = source_id_to_candidate_id.get(relation["target"], relation["target"])
        edges.append(
            {
                "source": source,
                "relation": relation["relation"],
                "target": target,
                "confidence": relation["confidence"],
                "source_type": relation["source_type"],
            }
        )

    for risk in _iter_navigation_items(normalized.get("navigation_relevance", {}).get("obstacles_or_risks", [])):
        target = source_id_to_candidate_id.get(risk.get("id", ""), risk.get("id"))
        if target:
            edges.append(
                {
                    "source": target,
                    "relation": "potential_risk",
                    "target": viewpoint["id"],
                    "confidence": 0.5,
                    "risk": risk.get("risk", "unknown"),
                    "source_type": "vlm_observation",
                }
            )

    return {
        "schema_version": "candidate_semantic_graph_v1",
        "source_document": normalized["source_document"],
        "source_image": normalized["source_image"],
        "association_mode": "no_geometry",
        "nodes": nodes,
        "edges": edges,
        "normalized_observations": normalized,
        "notes": [
            "VLM observations are soft evidence only.",
            "object_candidate nodes must not be treated as confirmed map objects until geometry or repeated observations validate them.",
        ],
    }


def _candidate_id(observation: dict[str, Any]) -> str:
    return f"candidate_{observation['source_object_id']}"


def _iter_navigation_items(items: Any) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        return []
    return [item for item in items if isinstance(item, dict)]
