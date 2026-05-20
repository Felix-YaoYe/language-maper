from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from semantic_nav_agent.mapping.build_observation_map import build_observation_maps
from semantic_nav_agent.mapping.map_associator import build_candidate_semantic_graph
from semantic_nav_agent.mapping.observation_normalizer import (
    normalize_image_region,
    normalize_photo_observations,
    normalize_relation,
    stable_slug,
)


class MappingTests(unittest.TestCase):
    def test_normalize_image_region(self) -> None:
        self.assertEqual(normalize_image_region("left side, front"), "front_left")
        self.assertEqual(normalize_image_region("background, center"), "back_center")
        self.assertEqual(normalize_image_region("foreground, right"), "front_right")

    def test_normalize_relation(self) -> None:
        self.assertEqual(normalize_relation("next_to"), "near")
        self.assertEqual(normalize_relation("in_back_of"), "behind")

    def test_stable_slug_handles_non_ascii_names(self) -> None:
        self.assertNotEqual(stable_slug("实验室"), "unknown")
        self.assertTrue(stable_slug("实验室").startswith("obs_"))

    def test_build_candidate_graph_from_valid_description(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "lab.description.json"
            path.write_text(json.dumps(_description_document()), encoding="utf-8")

            normalized = normalize_photo_observations(path)
            graph = build_candidate_semantic_graph(normalized)

        node_ids = {node["id"] for node in graph["nodes"]}
        self.assertIn("candidate_desk_1", node_ids)
        self.assertIn("candidate_box_1", node_ids)
        self.assertIn("cubicle_area", node_ids)
        self.assertTrue(
            any(edge["relation"] == "likely_contains" and edge["target"] == "candidate_desk_1" for edge in graph["edges"])
        )
        self.assertTrue(
            any(edge["relation"] == "near" and edge["source"] == "candidate_box_1" for edge in graph["edges"])
        )

    def test_build_observation_maps_writes_file(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_dir = root / "descriptions"
            output_dir = root / "maps"
            input_dir.mkdir()
            (input_dir / "lab.description.json").write_text(json.dumps(_description_document()), encoding="utf-8")

            written = build_observation_maps(input_dir, output_dir)

            self.assertEqual(len(written), 1)
            self.assertTrue(written[0].exists())
            data = json.loads(written[0].read_text(encoding="utf-8"))
            self.assertEqual(data["association_mode"], "no_geometry")


def _description_document() -> dict:
    return {
        "source_image": "lab.jpg",
        "parse_status": "valid_json",
        "description": {
            "scene_type": "office",
            "summary": "Office with desks and a door.",
            "regions": [
                {"id": "cubicle_area", "description": "Workspace area."},
                {"id": "background_area", "description": "Back area."},
            ],
            "objects": [
                {
                    "id": "desk_1",
                    "class": "desk",
                    "attributes": ["white"],
                    "location": "left side, front",
                    "confidence": 0.95,
                    "navigation_value": 0.8,
                },
                {
                    "id": "box_1",
                    "class": "box",
                    "attributes": ["cardboard"],
                    "location": "background, right",
                    "confidence": 0.85,
                    "navigation_value": 0.4,
                },
                {
                    "id": "door_1",
                    "class": "door",
                    "attributes": ["closed"],
                    "location": "background, center",
                    "confidence": 0.9,
                    "navigation_value": 0.5,
                },
            ],
            "spatial_relations": [
                {"source": "box_1", "relation": "next_to", "target": "door_1", "confidence": 0.8}
            ],
            "navigation_relevance": {
                "obstacles_or_risks": [{"id": "box_1", "risk": "minor_obstacle"}]
            },
            "text_observations": [],
            "uncertainty": [],
        },
    }


if __name__ == "__main__":
    unittest.main()
