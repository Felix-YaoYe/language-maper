from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from semantic_nav_agent.vision.photo_parser import (
    QwenVLClient,
    iter_images,
    output_path_for,
    parse_json_response,
)


class _FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class PhotoParserTests(unittest.TestCase):
    def test_parse_json_response_handles_markdown_fence(self) -> None:
        parsed = parse_json_response('```json\n{"scene_type": "lab"}\n```')
        self.assertEqual(parsed["scene_type"], "lab")

    def test_parse_json_response_repairs_missing_comma_before_key(self) -> None:
        parsed = parse_json_response('{"scene_type": "lab"\n"summary": "workspace"}')
        self.assertEqual(parsed["summary"], "workspace")

    def test_parse_json_response_repairs_missing_comma_between_objects(self) -> None:
        parsed = parse_json_response('{"objects": [{"id": "a"}\n{"id": "b"}]}')
        self.assertEqual(len(parsed["objects"]), 2)

    def test_parse_json_response_repairs_missing_final_brace(self) -> None:
        parsed = parse_json_response('{"scene_type": "office", "objects": []')
        self.assertEqual(parsed["scene_type"], "office")

    def test_iter_images_filters_supported_suffixes(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jpg").write_bytes(b"x")
            (root / "b.txt").write_text("skip", encoding="utf-8")
            (root / "c.webp").write_bytes(b"x")
            self.assertEqual([p.name for p in iter_images(root)], ["a.jpg", "c.webp"])

    def test_output_path_for_uses_description_suffix(self) -> None:
        path = output_path_for(Path("data/photos/lab.jpg"), Path("out"))
        self.assertEqual(path.as_posix(), "out/lab.description.json")

    def test_qwen_vl_client_sends_image_url_content(self) -> None:
        captured = {}
        content = {"scene_type": "lab", "objects": []}

        def fake_urlopen(request, timeout):
            captured["url"] = request.full_url
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return _FakeResponse({"choices": [{"message": {"content": json.dumps(content)}}]})

        with TemporaryDirectory() as tmp:
            image_path = Path(tmp) / "lab.jpg"
            image_path.write_bytes(b"fake-image")
            client = QwenVLClient(api_key="test-key", model="qwen-vl-plus", timeout=3.0)
            with patch("semantic_nav_agent.vision.photo_parser.urllib.request.urlopen", fake_urlopen):
                result = client.describe_image(image_path, "Return JSON.")

        self.assertEqual(result["description"], content)
        self.assertTrue(captured["url"].endswith("/chat/completions"))
        message_content = captured["body"]["messages"][0]["content"]
        self.assertEqual(message_content[0]["type"], "image_url")
        self.assertTrue(message_content[0]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(captured["body"]["response_format"]["type"], "json_object")


if __name__ == "__main__":
    unittest.main()
