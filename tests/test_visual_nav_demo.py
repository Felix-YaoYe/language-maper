from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from semantic_nav_agent.demo.visual_nav_demo import list_targets, run_visual_nav_demo


class VisualNavDemoTests(unittest.TestCase):
    def test_door_selects_background_area(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate_map.json"
            path.write_text(json.dumps(_candidate_map()), encoding="utf-8")
            result = run_visual_nav_demo("door", path)
        self.assertEqual(result["selected_path"], "path_B")
        self.assertEqual(result["selected_region"], "background_area")
        self.assertEqual(result["action_plan"], [{"action": "move_forward", "distance": "medium"}])
        self.assertIn("candidate_box_1", result["safety_note"])

    def test_desk_selects_cubicle_area(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate_map.json"
            path.write_text(json.dumps(_candidate_map()), encoding="utf-8")
            result = run_visual_nav_demo("desk", path)
        self.assertEqual(result["selected_path"], "path_A")
        self.assertEqual(result["selected_region"], "cubicle_area")
        self.assertEqual(
            result["action_plan"],
            [{"action": "turn_left", "angle_deg": 25}, {"action": "move_forward", "distance": "short"}],
        )
        self.assertIsNone(result["safety_note"])

    def test_list_targets_returns_regions_and_objects(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate_map.json"
            path.write_text(json.dumps(_candidate_map()), encoding="utf-8")
            result = list_targets(path)
        self.assertIn("background_area", result["region_targets"])
        self.assertIn("front_right_area", result["region_targets"])
        self.assertIn("door", result["object_targets"])
        self.assertIn("candidate_door_1", result["object_candidate_ids"])

    def test_missing_mug_uses_semantic_prior_to_select_desk_area(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate_map.json"
            path.write_text(json.dumps(_candidate_map()), encoding="utf-8")
            result = run_visual_nav_demo("mug", path)
        self.assertEqual(result["selected_path"], "path_A")
        selected = next(path for path in result["candidate_paths"] if path["path_id"] == result["selected_path"])
        self.assertFalse(selected["direct_visual_match"])
        self.assertIn("candidate_desk_1", selected["semantic_prior_evidence"]["related_object_matches"])
        self.assertIn("No direct visual match", result["reason"])


def _candidate_map() -> dict:
    return {
        "association_mode": "no_geometry",
        "nodes": [
            {
                "id": "viewpoint_1",
                "type": "visual_observation",
                "scene_type": "office",
                "summary": "Office workspace.",
            },
            {"id": "cubicle_area", "type": "region_candidate"},
            {"id": "background_area", "type": "region_candidate"},
            {
                "id": "candidate_desk_1",
                "type": "object_candidate",
                "class": "desk",
                "original_class": "desk",
                "image_region": "front_left",
                "region_hint": "cubicle_area",
                "confidence": 0.95,
                "navigation_value": 0.8,
            },
            {
                "id": "candidate_door_1",
                "type": "object_candidate",
                "class": "door",
                "original_class": "door",
                "image_region": "back_center",
                "region_hint": "background_area",
                "confidence": 0.95,
                "navigation_value": 0.5,
            },
            {
                "id": "candidate_box_1",
                "type": "object_candidate",
                "class": "box",
                "original_class": "box",
                "image_region": "back_right",
                "region_hint": "background_area",
                "confidence": 0.85,
                "navigation_value": 0.4,
            },
        ],
        "edges": [
            {
                "source": "background_area",
                "relation": "likely_contains",
                "target": "candidate_door_1",
                "confidence": 0.75,
            },
            {
                "source": "candidate_box_1",
                "relation": "near",
                "target": "candidate_door_1",
                "confidence": 0.8,
            },
            {
                "source": "candidate_box_1",
                "relation": "potential_risk",
                "target": "viewpoint_1",
                "risk": "minor_obstacle",
                "confidence": 0.5,
            },
        ],
    }


if __name__ == "__main__":
    unittest.main()
