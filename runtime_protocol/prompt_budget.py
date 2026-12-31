"""Prompt assembly helpers that drop whole items instead of slicing JSON mid-string."""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping, Sequence


def fit_json_text(
    value: Any,
    max_chars: int,
    *,
    field: str,
) -> tuple[str, Mapping[str, Any] | None]:
    """Serialize value to JSON; shrink lists by dropping tail items until within budget."""

    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    def dumps(payload: Any) -> str:
        return json.dumps(payload, ensure_ascii=True, default=str)

    if isinstance(value, list):
        working = list(value)
        dropped = 0
        text = dumps(working)
        while len(text) > max_chars and working:
            working.pop()
            dropped += 1
            text = dumps(working)
        if len(text) > max_chars:
            return "", {"field": field, "dropped_items": dropped, "overflow": True}
        if dropped:
            return text, {"field": field, "dropped_items": dropped, "overflow": False}
        return text, None

    text = dumps(value)
    if len(text) <= max_chars:
        return text, None
    return "", {"field": field, "overflow": True, "char_len": len(text)}


def fit_text_lines(
    lines: Sequence[str],
    max_chars: int,
    *,
    field: str,
    separator: str = "\n",
) -> tuple[str, Mapping[str, Any] | None]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    kept: list[str] = []
    dropped = 0
    for line in lines:
        candidate = separator.join([*kept, line]) if kept else line
        if len(candidate) > max_chars and kept:
            dropped += len(lines) - len(kept)
            break
        if len(candidate) > max_chars:
            return "", {"field": field, "overflow": True}
        kept.append(line)
    else:
        return separator.join(kept), None
    return separator.join(kept), {"field": field, "dropped_lines": dropped}
