"""Shared Deep Research runtime error payloads."""

from __future__ import annotations

from typing import Any, Iterable


DEEP_RESEARCH_INCOMPLETE_TODOS_MESSAGE = (
    "The runtime finished before all research todos reached a terminal state."
)


def deep_research_incomplete_todos_payload(non_terminal_todo_ids: Iterable[str]) -> dict[str, Any]:
    ids = sorted({str(value) for value in non_terminal_todo_ids if str(value).strip()})
    return {
        "code": "deep_research_incomplete_todos",
        "message": DEEP_RESEARCH_INCOMPLETE_TODOS_MESSAGE,
        "safe_message": DEEP_RESEARCH_INCOMPLETE_TODOS_MESSAGE,
        "retryable": True,
        "details": {"non_terminal_todo_ids": ids},
    }