"""Shared deep-research todo field contracts for runtime and product layers."""

from __future__ import annotations

from typing import Any, Mapping

BROWSER_RESEARCHER_PROFILE_ID = "browser_researcher"

NON_TERMINAL_TODO_STATUSES = frozenset({"pending", "ready", "running"})


def task_todos_include_non_terminal(todos: Any) -> bool:
    if not isinstance(todos, list):
        return False
    return any(
        isinstance(row, Mapping) and str(row.get("status") or "") in NON_TERMINAL_TODO_STATUSES
        for row in todos
    )


def non_terminal_todo_ids(todos: Any) -> list[str]:
    if not isinstance(todos, list):
        return []
    return [
        str(row.get("id") or "")
        for row in todos
        if isinstance(row, Mapping)
        and str(row.get("id") or "")
        and str(row.get("status") or "") in NON_TERMINAL_TODO_STATUSES
    ]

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


def plan_todo_immutable_fields_by_id(plan_json: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    rows = (plan_json or {}).get("todos") if isinstance(plan_json, Mapping) else None
    if not isinstance(rows, list):
        return {}
    return {
        str(row.get("id")): completed_todo_immutable_plan_fields(row)
        for row in rows
        if isinstance(row, Mapping) and row.get("id") is not None
    }


def _immutable_fields_from_runtime_todo(todo: Any) -> dict[str, Any]:
    return completed_todo_immutable_plan_fields({
        "title": todo.title,
        "description": todo.description,
        "completion_criteria": todo.completion_criteria,
        "dependency_ids": list(getattr(todo, "dependency_ids_json", None) or []),
        "priority": int(getattr(todo, "priority", 0) or 0),
        "required": bool(getattr(todo, "required", True)),
        "profile_id": getattr(todo, "profile_id", ""),
        "requires_thread_capture": getattr(todo, "requires_thread_capture", False),
        "evidence_expectations": list(getattr(todo, "evidence_expectations", None) or []),
    })


def runtime_task_todo_state_dict(todo: Any) -> dict[str, Any]:
    """Graph-state task_todos payload including every immutable completed-todo plan field."""

    immutable = _immutable_fields_from_runtime_todo(todo)
    payload: dict[str, Any] = {
        "id": str(todo.id),
        **immutable,
        "status": str(todo.status),
        "attempt": int(todo.attempt),
        "max_attempts": int(todo.max_attempts),
        "progress": int(todo.progress),
        "result_summary": todo.result_summary,
        "artifact_ids": list(todo.artifact_ids_json or []),
        "version": int(todo.version),
    }
    execution_key = getattr(todo, "execution_key", None)
    if execution_key:
        payload["execution_key"] = str(execution_key)
    if bool(getattr(todo, "manual_step_failure_retry", False)):
        payload["manual_step_failure_retry"] = True
    return payload


DEPENDENCY_FAILED_SUMMARY_PREFIX = "dependency_failed:"


def parse_dependency_failed_summary(summary: str) -> frozenset[str]:
    text = str(summary or "").strip()
    if not text.startswith(DEPENDENCY_FAILED_SUMMARY_PREFIX):
        return frozenset()
    body = text[len(DEPENDENCY_FAILED_SUMMARY_PREFIX) :]
    return frozenset(part.strip() for part in body.split(",") if part.strip())


def todo_blocked_by_dependency_failure(todo: Mapping[str, Any], failed_todo_id: str) -> bool:
    if str(todo.get("status") or "") != "blocked":
        return False
    failed_id = str(failed_todo_id or "").strip()
    if not failed_id:
        return False
    if failed_id in parse_dependency_failed_summary(str(todo.get("result_summary") or "")):
        return True
    raw_deps = todo.get("dependency_ids") or todo.get("dependency_ids_json") or []
    if isinstance(raw_deps, list):
        return failed_id in {str(value).strip() for value in raw_deps if str(value).strip()}
    return False


def completed_todo_repair_snapshot(todo: Mapping[str, Any]) -> dict[str, Any]:
    """Fields the planner repair prompt must copy verbatim for completed todos."""

    return {
        "id": str(todo.get("id") or ""),
        "status": str(todo.get("status") or ""),
        **completed_todo_immutable_plan_fields(todo),
    }
