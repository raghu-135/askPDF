"""Shared deep-research todo field contracts for runtime and product layers."""

from __future__ import annotations

from typing import Any, Mapping

BROWSER_RESEARCHER_PROFILE_ID = "browser_researcher"

# Planner must set requires_thread_capture explicitly; browser todos default to False.
DEFAULT_BROWSER_REQUIRES_THREAD_CAPTURE = False


def todo_requires_thread_capture(todo: Mapping[str, Any] | None) -> bool:
    """True only when the todo carries requires_thread_capture=true."""

    if not isinstance(todo, Mapping):
        return False
    return todo.get("requires_thread_capture") is True