"""Dependency-neutral JSON parsing helpers."""

from __future__ import annotations

import json
from typing import Any


def safe_json_object(raw: str) -> dict[str, Any]:
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    return parsed
