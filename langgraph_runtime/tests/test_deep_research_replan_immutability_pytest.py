from __future__ import annotations

import json

import pytest

from langgraph_runtime.workflows.deep_research_nodes import _decode_research_plan
from runtime_protocol.deep_research_todo import completed_todo_repair_snapshot


def _completed_browser_capture_todo() -> dict:
    return {
        "id": "todo-1",
        "title": "Capture workbench page",
        "description": "Browse and save capture",
        "completion_criteria": "Durable capture in thread",
        "dependency_ids": [],
        "priority": 80,
        "required": True,
        "profile_id": "browser_researcher",
        "status": "completed",
        "requires_thread_capture": True,
        "evidence_expectations": ["thread_page_capture"],
    }


def _plan_todo_from_completed(*, requires_thread_capture: bool) -> dict:
    completed = _completed_browser_capture_todo()
    return {
        **{key: value for key, value in completed.items() if key != "status"},
        "requires_thread_capture": requires_thread_capture,
    }


def _plan_payload(*, requires_thread_capture: bool) -> str:
    payload = {
        "objective": "Research objective",
        "success_criteria": ["Done"],
        "assumptions": [],
        "constraints": [],
        "incorporated_correction_ids": [],
        "plan_repair_warnings": [],
        "todos": [
            _plan_todo_from_completed(requires_thread_capture=requires_thread_capture),
            {
                "id": "todo-2",
                "title": "Synthesize",
                "description": "Write up",
                "completion_criteria": "Report",
                "dependency_ids": ["todo-1"],
                "priority": 50,
                "required": True,
                "profile_id": "document_researcher",
                "evidence_expectations": [],
                "requires_thread_capture": False,
            },
        ],
    }
    return json.dumps(payload)


def test_replan_rejects_completed_todo_thread_capture_change():
    enabled_profiles = ["browser_researcher", "document_researcher"]
    prior = [_completed_browser_capture_todo()]
    validation = _decode_research_plan(
        _plan_payload(requires_thread_capture=False),
        stage="repair_1",
        enabled_profiles=enabled_profiles,
        max_todos=50,
        prior_todos=prior,
    )
    assert not validation.valid
    assert any(error.code == "completed_todo_changed" and "requires_thread_capture" in error.path for error in validation.errors)


def test_replan_repair_snapshot_includes_capture_fields():
    prior = _completed_browser_capture_todo()
    snapshot = completed_todo_repair_snapshot(prior)
    assert snapshot["requires_thread_capture"] is True
    assert snapshot["evidence_expectations"] == ["thread_page_capture"]


def test_replan_valid_plan_preserves_thread_capture_for_resume():
    enabled_profiles = ["browser_researcher", "document_researcher"]
    prior = [_completed_browser_capture_todo()]
    validation = _decode_research_plan(
        _plan_payload(requires_thread_capture=True),
        stage="repair_1",
        enabled_profiles=enabled_profiles,
        max_todos=50,
        prior_todos=prior,
    )
    assert validation.valid
    assert validation.normalized_plan is not None
    completed = next(todo for todo in validation.normalized_plan.todos if todo.id == "todo-1")
    assert completed.requires_thread_capture is True
    assert completed.evidence_expectations == ["thread_page_capture"]
