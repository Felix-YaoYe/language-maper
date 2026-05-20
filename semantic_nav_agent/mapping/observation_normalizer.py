from __future__ import annotations

import json
import re
import hashlib
from pathlib import Path
from typing import Any

from semantic_nav_agent.vision.photo_parser import VisionJSONParseError, parse_json_response


CLASS_ALIASES = {
    "cubicle_wall": "partition",
    "partition_wall": "partition",
    "stool": "chair_like",
    "carton": "box",
    "cardboard_box": "box",
    "vent": "ceiling_vent",
}

RELATION_ALIASES = {
    "next_to": "near",
    "beside": "near",
    "adjacent_to": "near",
    "in_back_of": "behind",
    "in_front": "in_front_of",
}


def slug(value: Any, default: str = "unknown") -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9_\-\s]+", "", text)
    text = re.sub(r"[\s\-]+", "_", text).strip("_")
    return text or default


def normalize_class(value: Any) -> str:
    item = slug(value, default="object")
    return CLASS_ALIASES.get(item, item)


def normalize_relation(value: Any) -> str:
    item = slug(value, default="related_to")
    return RELATION_ALIASES.get(item, item)


def normalize_image_region(location: Any) -> str:
    text = str(location or "").lower()
    if any(token in text for token in ["foreground", "front", "near"]):
        row = "front"
    elif any(token in text for token in ["background", "back", "rear", "far"]):
        row = "back"
    elif "ceiling" in text:
        row = "upper"
    else:
        row = "middle"

    if "left" in text:
        col = "left"
    elif "right" in text:
        col = "right"
    elif any(token in text for token in ["center", "middle"]):
        col = "center"
    else:
        col = "center"
    return f"{row}_{col}"


def load_photo_description(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        document = json.load(f)

    description = document.get("description", {})
    if document.get("parse_status") == "invalid_json" and document.get("raw_response"):
        try:
            description = parse_json_response(document["raw_response"])
        except VisionJSONParseError:
            pass

    return {
        "source_document": str(Path(path).resolve()),
        "source_image": document.get("source_image"),
        "parse_status": document.get("parse_status"),
        "description": description,
        "raw_document": document,
    }


def normalize_photo_observations(path: str | Path, viewpoint_id: str | None = None) -> dict[str, Any]:
    loaded = load_photo_description(path)
    description = loaded["description"]
    source_stem = Path(path).stem.replace(".description", "")
    viewpoint = viewpoint_id or f"viewpoint_{stable_slug(source_stem)}"

    regions = []
    for region in description.get("regions", []):
        if isinstance(region, str):
            region_id = slug(region, default="region")
            regions.append({"id": region_id, "label": region, "description": ""})
        elif isinstance(region, dict):
            region_id = slug(region.get("id") or region.get("label") or region.get("description"), default="region")
            regions.append(
                {
                    "id": region_id,
                    "label": region.get("label", region_id),
                    "description": region.get("description", ""),
                }
            )

    observations = []
    object_region = _default_object_region(regions)
    for index, item in enumerate(description.get("objects", []), start=1):
        if not isinstance(item, dict):
            continue
        original_id = slug(item.get("id"), default=f"object_{index}")
        object_class = normalize_class(item.get("class"))
        image_region = normalize_image_region(item.get("location"))
        observations.append(
            {
                "obs_id": f"{viewpoint}_obs_{index:03d}",
                "source_object_id": original_id,
                "class": object_class,
                "original_class": item.get("class"),
                "attributes": item.get("attributes", []),
                "location_text": item.get("location", ""),
                "image_region": image_region,
                "region_hint": _region_hint_for_image_region(image_region, regions, object_region),
                "confidence": _as_float(item.get("confidence"), default=0.5),
                "navigation_value": _as_float(item.get("navigation_value"), default=0.0),
                "position": None,
                "position_confidence": 0.0,
                "source": "qwen_vl",
                "viewpoint_id": viewpoint,
            }
        )

    relations = []
    for relation in description.get("spatial_relations", []):
        if not isinstance(relation, dict):
            continue
        relations.append(
            {
                "source": slug(relation.get("source"), default="unknown"),
                "relation": normalize_relation(relation.get("relation")),
                "target": slug(relation.get("target"), default="unknown"),
                "confidence": _as_float(relation.get("confidence"), default=0.5),
                "source_type": "vlm_observation",
            }
        )

    navigation_relevance = description.get("navigation_relevance", {})
    return {
        "source_document": loaded["source_document"],
        "source_image": loaded["source_image"],
        "viewpoint": {
            "id": viewpoint,
            "type": "visual_observation",
            "scene_type": normalize_class(description.get("scene_type", "unknown")),
            "summary": description.get("summary", ""),
            "pose": None,
            "region": None,
        },
        "regions": regions,
        "observations": observations,
        "relations": relations,
        "navigation_relevance": navigation_relevance,
        "uncertainty": description.get("uncertainty", []),
    }


def _default_object_region(regions: list[dict[str, Any]]) -> str | None:
    if not regions:
        return None
    for region in regions:
        if region["id"] not in {"background_area", "unknown"}:
            return region["id"]
    return regions[0]["id"]


def stable_slug(value: Any) -> str:
    item = slug(value, default="")
    if item:
        return item
    digest = hashlib.sha1(str(value).encode("utf-8")).hexdigest()[:8]
    return f"obs_{digest}"


def _region_hint_for_image_region(
    image_region: str,
    regions: list[dict[str, Any]],
    default_region: str | None,
) -> str | None:
    if not regions:
        return None
    if image_region.startswith("back"):
        for region in regions:
            if "background" in region["id"] or "back" in region["id"]:
                return region["id"]
    if image_region.startswith("front"):
        for region in regions:
            if "front" in region["id"] or "cubicle" in region["id"] or "workspace" in region["id"]:
                return region["id"]
    return default_region


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
