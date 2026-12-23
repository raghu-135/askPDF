"""Shared Deep Research plan validation (dependency-safe)."""

from __future__ import annotations

from typing import Any, Mapping


def plan_dependency_errors(raw: Mapping[str, Any]) -> list[dict[str, str]]:
    """Return structured errors when todos reference unknown dependency ids."""

    if not isinstance(raw, Mapping):
        return [{"path": "", "code": "plan_invalid", "message": "plan must be an object"}]
    todos = raw.get("todos")
    if not isinstance(todos, list):
        return []
    by_id = {
        str(item.get("id")).strip(): item
        for item in todos
        if isinstance(item, dict) and str(item.get("id") or "").strip()
    }
    errors: list[dict[str, str]] = []
    for todo in todos:
        if not isinstance(todo, dict):
            continue
        todo_id = str(todo.get("id") or "").strip() or "(unknown)"
        deps = [str(value).strip() for value in (todo.get("dependency_ids") or []) if str(value).strip()]
        missing = sorted(set(deps) - set(by_id))
        if missing:
            errors.append({
                "path": f"todos.{todo_id}.dependency_ids",
                "code": "plan_unknown_dependency",
                "message": f"Unknown dependency ids: {', '.join(missing)}",
            })
    return errors