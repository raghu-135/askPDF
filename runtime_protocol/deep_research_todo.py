"""Shared deep-research todo field contracts for runtime and product layers."""

from __future__ import annotations

from typing import Any, Mapping

BROWSER_RESEARCHER_PROFILE_ID = "browser_researcher"

# Planner must set requires_thread_capture explicitly; browser todos default to False.
DEFAULT_BROWSER_REQUIRES_THREAD_CAPTURE = False

COMPLETED_TODO_PLAN_FIELD_DEFAULTS: dict[str, Any] = {
    "dependency_ids": [],
    "priority": 50,
    "required": True,
    "evidence_expectations": [],
}

COMPLETED_TODO_IMMUTABLE_PLAN_FIELD_NAMES: tuple[str, ...] = (
    "title",
    "description",
    "completion_criteria",
    "dependency_ids",
    "priority",
    "required",
    "profile_id",
    "requires_thread_capture",
    "evidence_expectations",
)

COMPLETED_TODO_REPAIR_SNAPSHOT_FIELD_NAMES: tuple[str, ...] = (
    "id",
    *COMPLETED_TODO_IMMUTABLE_PLAN_FIELD_NAMES,
    "status",
)


def todo_requires_thread_capture(todo: Mapping[str, Any] | None) -> bool:
    """True only when the todo carries requires_thread_capture=true."""

    if not isinstance(todo, Mapping):
        return False
    return todo.get("requires_thread_capture") is True


def _normalize_profile_id(value: Any) -> str:
    if hasattr(value, "value"):
        return str(value.value)
    return str(value or "")


def completed_todo_immutable_plan_fields(todo: Mapping[str, Any]) -> dict[str, Any]:
    """Normalized immutable plan fields for a completed todo (runtime or product)."""

    defaults = COMPLETED_TODO_PLAN_FIELD_DEFAULTS
    return {
        "title": str(todo.get("title") or ""),
        "description": str(todo.get("description") or ""),
        "completion_criteria": str(todo.get("completion_criteria") or ""),
        "profile_id": _normalize_profile_id(todo.get("profile_id")),
        "dependency_ids": list(todo.get("dependency_ids") or defaults["dependency_ids"]),
        "priority": int(todo.get("priority") if todo.get("priority") is not None else defaults["priority"]),
        "required": bool(todo.get("required", defaults["required"])),
        "requires_thread_capture": todo_requires_thread_capture(todo),
        "evidence_expectations": list(todo.get("evidence_expectations") or defaults["evidence_expectations"]),
    }


def completed_todo_repair_snapshot(todo: Mapping[str, Any]) -> dict[str, Any]:
    """Fields the planner repair prompt must copy verbatim for completed todos."""

    return {
        "id": str(todo.get("id") or ""),
        "status": str(todo.get("status") or ""),
        **completed_todo_immutable_plan_fields(todo),
    }