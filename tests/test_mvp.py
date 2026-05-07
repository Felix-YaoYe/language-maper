from __future__ import annotations

import unittest

from semantic_nav_agent.main import run_task
from semantic_nav_agent.verifier.safety_verifier import SafetyVerifier


class MvpDecisionTests(unittest.TestCase):
    def test_mug_task_prefers_kitchen_path(self) -> None:
        result = run_task("data/tasks/mug_task.json")
        self.assertEqual(result["decision"]["selected_path"], "path_A")
        self.assertTrue(result["verification"]["passed"])
        self.assertGreater(result["candidate_paths"][0]["semantic_relevance"]["score"], 0.5)

    def test_change_task_avoids_blocked_direct_path(self) -> None:
        result = run_task("data/tasks/mug_change_task.json")
        self.assertEqual(result["decision"]["selected_path"], "path_B")
        self.assertTrue(result["verification"]["passed"])
        path_a = next(path for path in result["candidate_paths"] if path["path_id"] == "path_A")
        self.assertEqual(path_a["change_impact"]["status"], "blocked")

    def test_verifier_rejects_invented_path(self) -> None:
        result = run_task("data/tasks/mug_task.json")
        verifier = SafetyVerifier()
        verification = verifier.verify(
            {
                "selected_path": "path_Z",
                "selected_waypoint": [0, 0],
                "fallback_path": "path_A",
            },
            result["candidate_paths"],
        )
        self.assertFalse(verification["passed"])


if __name__ == "__main__":
    unittest.main()
