"""Canonical agent task identity in tool execution contexts (LangGraph + MCP/Hermes)."""

from __future__ import annotations

from typing import Any, Mapping


def task_id_from_extensions(extensions: Mapping[str, Any] | None) -> str | None:
    """Resolve the product agent-task id from tool invocation extensions."""

    if not isinstance(extensions, Mapping):
        return None
    for key in ("task_id", "agent_task_id"):
        raw = extensions.get(key)
        if raw in (None, ""):
            continue
        value = str(raw).strip()
        if value:
            return value
    return None


def bind_task_id_extensions(
    extensions: Mapping[str, Any] | None,
    task_id: str,
) -> dict[str, Any]:
    """Write both canonical and legacy extension keys for task-scoped tools."""

    bound = str(task_id or "").strip()
    if not bound:
        raise ValueError("task_id is required")
    merged = dict(extensions or {})
    merged["task_id"] = bound
    merged["agent_task_id"] = bound
    return merged