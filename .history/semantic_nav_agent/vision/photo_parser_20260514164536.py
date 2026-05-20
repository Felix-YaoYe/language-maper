from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_VL_MODEL = "qwen-vl-plus"
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class VisionAPIError(RuntimeError):
    pass


class VisionJSONParseError(ValueError):
    def __init__(self, message: str, raw_content: str):
        super().__init__(message)
        self.raw_content = raw_content


class QwenVLClient:
    """Minimal DashScope/OpenAI-compatible Qwen-VL HTTP client."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 90.0,
    ):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY")
        self.model = model or os.getenv("QWEN_VL_MODEL") or DEFAULT_VL_MODEL
        self.base_url = (base_url or os.getenv("QWEN_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
        self.timeout = timeout

        if not self.api_key:
            raise VisionAPIError(
                "Missing Qwen API key. Set DASHSCOPE_API_KEY or QWEN_API_KEY before calling Qwen-VL."
            )

    def describe_image(self, image_path: Path, prompt: str) -> dict[str, Any]:
        mime_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
        image_data_url = self._image_to_data_url(image_path, mime_type)
        request_body = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 1200,
            "response_format": {"type": "json_object"},
        }
        payload = self._post_chat_completions(request_body)
        content = self._extract_content(payload)
        parse_error = None
        try:
            parsed = parse_json_response(content)
            parse_status = "valid_json"
        except VisionJSONParseError as exc:
            parsed = {
                "scene_type": "unknown",
                "summary": "The model response could not be parsed as valid JSON.",
                "regions": [],
                "objects": [],
                "spatial_relations": [],
                "navigation_relevance": {
                    "candidate_goal_regions": [],
                    "obstacles_or_risks": [],
                    "useful_landmarks": [],
                    "semantic_map_hints": [],
                },
                "text_observations": [],
                "uncertainty": ["invalid_json_response"],
            }
            parse_status = "invalid_json"
            parse_error = str(exc)
        return {
            "model": self.model,
            "base_url": self.base_url,
            "parse_status": parse_status,
            "parse_error": parse_error,
            "raw_response": content,
            "description": parsed,
            "usage": payload.get("usage"),
        }

    def _post_chat_completions(self, request_body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(request_body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise VisionAPIError(f"Qwen-VL API HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise VisionAPIError(f"Qwen-VL API request failed: {exc.reason}") from exc

    def _extract_content(self, payload: dict[str, Any]) -> str:
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise VisionAPIError(f"Unexpected Qwen-VL response shape: {payload}") from exc
        if isinstance(content, str):
            return content
        if isinstance(content, dict):
            return json.dumps(content, ensure_ascii=False)
        raise VisionAPIError(f"Unexpected Qwen-VL content type: {type(content).__name__}")

    def _image_to_data_url(self, image_path: Path, mime_type: str) -> str:
        with image_path.open("rb") as f:
            encoded = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime_type};base64,{encoded}"


def build_scene_description_prompt() -> str:
    return (
        "Analyze this indoor scene for a semantic navigation agent. "
        "Return only one compact valid JSON object, with no Markdown and no extra text. "
        "Do not use trailing commas. Put commas between every field and every array item. "
        "Use concise English labels in snake_case where possible. "
        "Limit objects to the 20 most navigation-relevant visible objects. "
        "The JSON object must contain these fields: "
        "scene_type, summary, regions, objects, spatial_relations, navigation_relevance, "
        "text_observations, uncertainty. "
        "objects must be an array of objects with fields id, class, attributes, location, "
        "confidence, and navigation_value. "
        "spatial_relations must be an array of objects with source, relation, target, confidence. "
        "navigation_relevance must include candidate_goal_regions, obstacles_or_risks, "
        "useful_landmarks, and semantic_map_hints."
    )


def parse_json_response(content: str) -> dict[str, Any]:
    text = _extract_json_text(content)
    attempts = [text, _repair_common_json_errors(text)]
    last_error: json.JSONDecodeError | None = None
    for candidate in attempts:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
    assert last_error is not None
    raise VisionJSONParseError(
        f"Invalid JSON response at line {last_error.lineno}, column {last_error.colno}: {last_error.msg}",
        raw_content=content,
    ) from last_error


def _extract_json_text(content: str) -> str:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    if start == -1:
        return text
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return text[start:]


def _repair_common_json_errors(text: str) -> str:
    repaired = text
    repaired = re.sub(r",(\s*[}\]])", r"\1", repaired)
    repaired = re.sub(r"([}\]\"0-9])\s*\n\s*(\"[A-Za-z0-9_ -]+\"\s*:)", r"\1,\n\2", repaired)
    repaired = re.sub(r"}\s*\n\s*{", "},\n{", repaired)
    repaired = re.sub(r"]\s*\n\s*\"", "],\n\"", repaired)
    repaired = re.sub(r"}\s*\n\s*\"", "},\n\"", repaired)
    return _close_unbalanced_json(repaired)


def _close_unbalanced_json(text: str) -> str:
    stack: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            stack.append("}")
        elif char == "[":
            stack.append("]")
        elif char in {"}", "]"} and stack and stack[-1] == char:
            stack.pop()
    if in_string:
        text += '"'
    return text + "".join(reversed(stack))


def find_photo_dir(explicit: str | Path | None = None) -> Path:
    if explicit:
        return resolve_path(explicit)
    candidates = [PROJECT_ROOT / "data" / "photos", PROJECT_ROOT / "data" / "photo"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def resolve_path(path: str | Path) -> Path:
    value = Path(path)
    if value.is_absolute():
        return value
    return (PROJECT_ROOT / value).resolve()


def iter_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(
        path for path in input_path.iterdir() if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def output_path_for(image_path: Path, output_dir: Path) -> Path:
    return output_dir / f"{image_path.stem}.description.json"


def parse_photos(
    input_path: str | Path | None = None,
    output_dir: str | Path = PROJECT_ROOT / "data" / "photo_descriptions",
    model: str | None = None,
    base_url: str | None = None,
    timeout: float = 90.0,
) -> list[Path]:
    source = find_photo_dir(input_path)
    output = resolve_path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    images = iter_images(source)
    if not images:
        raise FileNotFoundError(f"No supported images found in {source}")

    client = QwenVLClient(model=model, base_url=base_url, timeout=timeout)
    prompt = build_scene_description_prompt()
    written: list[Path] = []
    for image_path in images:
        result = client.describe_image(image_path, prompt)
        target = output_path_for(image_path, output)
        if result.get("parse_status") == "invalid_json":
            raw_target = output / f"{image_path.stem}.raw_response.txt"
            with raw_target.open("w", encoding="utf-8") as f:
                f.write(result["raw_response"])
            result["raw_response_file"] = str(raw_target.resolve())
        document = {
            "source_image": str(image_path.resolve()),
            "description_schema_version": "photo_scene_v1",
            **result,
        }
        with target.open("w", encoding="utf-8") as f:
            json.dump(document, f, ensure_ascii=False, indent=2)
        written.append(target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse local photos into structured JSON with Qwen-VL.")
    parser.add_argument("--input", default=None, help="Image file or directory. Defaults to data/photos, then data/photo.")
    parser.add_argument("--output-dir", default="data/photo_descriptions", help="Directory for JSON outputs.")
    parser.add_argument("--model", default=None, help=f"Qwen-VL model name. Defaults to {DEFAULT_VL_MODEL}.")
    parser.add_argument("--base-url", default=None, help=f"OpenAI-compatible base URL. Defaults to {DEFAULT_QWEN_BASE_URL}.")
    parser.add_argument("--timeout", type=float, default=90.0, help="API timeout in seconds.")
    args = parser.parse_args()

    written = parse_photos(
        input_path=args.input,
        output_dir=args.output_dir,
        model=args.model,
        base_url=args.base_url,
        timeout=args.timeout,
    )
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
