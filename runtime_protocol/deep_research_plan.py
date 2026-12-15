"""Shared Deep Research plan normalization (dependency-safe)."""

from __future__ import annotations

from typing import Any, Mapping


def repair_plan_todo_dependencies(raw: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Drop todo dependency_ids that reference missing todos; return warnings."""

    if not isinstance(raw, Mapping):
        return {}, []
    data = dict(raw)
    todos = data.get("todos")
    if not isinstance(todos, list):
        return data, []
    by_id = {
        str(item.get("id")).strip(): item
        for item in todos
        if isinstance(item, dict) and str(item.get("id") or "").strip()
    }
    warnings: list[str] = []
    for todo in todos:
        if not isinstance(todo, dict):
            continue
        todo_id = str(todo.get("id") or "").strip()
        deps = [str(value).strip() for value in (todo.get("dependency_ids") or []) if str(value).strip()]
        valid = [value for value in deps if value in by_id]
        missing = sorted(set(deps) - set(by_id))
        if missing:
            warnings.append(f"todo {todo_id or '(unknown)'}: dropped unknown dependencies {', '.join(missing)}")
            todo["dependency_ids"] = valid
    if warnings:
        existing = [str(value) for value in (data.get("plan_repair_warnings") or []) if str(value).strip()]
        data["plan_repair_warnings"] = list(dict.fromkeys([*existing, *warnings]))
    return data, warnings