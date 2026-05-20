from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


DEFAULT_QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_QWEN_MODEL = "qwen-plus"


class QwenAPIError(RuntimeError):
    pass


class QwenDecisionBackend:
    """Qwen/DashScope OpenAI-compatible chat backend for navigation decisions."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
    ):
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY")
        self.model = model or os.getenv("QWEN_MODEL") or DEFAULT_QWEN_MODEL
        self.base_url = (base_url or os.getenv("QWEN_BASE_URL") or DEFAULT_QWEN_BASE_URL).rstrip("/")
        self.timeout = timeout

        if not self.api_key:
            raise QwenAPIError(
                "Missing Qwen API key. Set DASHSCOPE_API_KEY or QWEN_API_KEY before using --backend qwen."
            )

    def __call__(self, prompt: str) -> str:
        request_body = self._build_request_body(prompt)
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
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise QwenAPIError(f"Qwen API HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise QwenAPIError(f"Qwen API request failed: {exc.reason}") from exc

        return self._extract_content(payload)

    def _build_request_body(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a constrained semantic navigation decision agent. "
                        "Return only valid JSON that matches the requested schema."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": 700,
            "response_format": self._decision_response_format(),
        }

    def _decision_response_format(self) -> dict[str, Any]:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "navigation_decision",
                "description": "A constrained path selection decision for semantic navigation.",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "selected_path": {"type": "string"},
                        "selected_waypoint": {
                            "type": "array",
                            "items": {"type": "number"},
                            "minItems": 2,
                            "maxItems": 2,
                        },
                        "decision": {"type": "string", "enum": ["explore", "replan", "stop"]},
                        "reason": {"type": "string"},
                        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        "fallback_path": {"type": "string"},
                        "rejected_paths": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "path_id": {"type": "string"},
                                    "reason": {"type": "string"},
                                },
                                "required": ["path_id", "reason"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": [
                        "selected_path",
                        "selected_waypoint",
                        "decision",
                        "reason",
                        "confidence",
                        "fallback_path",
                        "rejected_paths",
                    ],
                    "additionalProperties": False,
                },
            },
        }

    def _extract_content(self, payload: dict[str, Any]) -> str:
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise QwenAPIError(f"Unexpected Qwen API response shape: {payload}") from exc

        if isinstance(content, str):
            return content
        if isinstance(content, dict):
            return json.dumps(content, ensure_ascii=False)
        raise QwenAPIError(f"Unexpected Qwen message content type: {type(content).__name__}")
