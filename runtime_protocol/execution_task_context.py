"""Canonical agent task identity in tool execution contexts (LangGraph + MCP/Hermes)."""

from __future__ import annotations

from typing import Any, Mapping


def artifact_task_id_from_extensions(
    extensions: Mapping[str, Any] | None,
    *,
    run_id: str | None = None,
) -> str | None:
    """Resolve agent-task id for canvas artifacts, ignoring LangGraph token fallbacks."""

    if not isinstance(extensions, Mapping):
        return None
    approval = extensions.get("approval_task_id")
    if approval not in (None, ""):
        value = str(approval).strip()
        if value:
            return value
    task_id = task_id_from_extensions(extensions)
    if not task_id:
        return None
    if run_id and task_id == str(run_id).strip():
        return None
    return task_id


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