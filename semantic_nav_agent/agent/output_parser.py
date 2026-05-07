from __future__ import annotations

import json
from typing import Any


class OutputParser:
    REQUIRED = {"selected_path", "selected_waypoint", "decision", "reason", "confidence", "fallback_path"}

    def parse_json(self, response: str | dict[str, Any]) -> dict[str, Any]:
        if isinstance(response, dict):
            data = response
        else:
            data = json.loads(response)
        missing = self.REQUIRED.difference(data)
        if missing:
            raise ValueError(f"Decision response is missing required fields: {sorted(missing)}")
        return data
