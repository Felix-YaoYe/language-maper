from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from semantic_nav_agent.agent.qwen_backend import QwenDecisionBackend


class _FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class QwenBackendTests(unittest.TestCase):
    def test_qwen_backend_sends_schema_request_and_extracts_content(self) -> None:
        captured = {}
        decision = {
            "selected_path": "path_A",
            "selected_waypoint": [8.0, 1.0],
            "decision": "explore",
            "reason": "Kitchen has the strongest semantic and memory evidence.",
            "confidence": 0.86,
            "fallback_path": "path_B",
            "rejected_paths": [{"path_id": "path_C", "reason": "Low semantic relevance."}],
        }

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            captured["authorization"] = request.get_header("Authorization")
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return _FakeResponse({"choices": [{"message": {"content": json.dumps(decision)}}]})

        backend = QwenDecisionBackend(
            api_key="test-key",
            model="qwen-plus",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            timeout=12.0,
        )
        with patch("semantic_nav_agent.agent.qwen_backend.urllib.request.urlopen", fake_urlopen):
            content = backend("Please choose a path and output JSON.")

        self.assertEqual(json.loads(content), decision)
        self.assertEqual(
            captured["url"],
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
        )
        self.assertEqual(captured["timeout"], 12.0)
        self.assertEqual(captured["authorization"], "Bearer test-key")
        self.assertEqual(captured["body"]["model"], "qwen-plus")
        self.assertEqual(captured["body"]["response_format"]["type"], "json_schema")
        self.assertTrue(captured["body"]["response_format"]["json_schema"]["strict"])


if __name__ == "__main__":
    unittest.main()
