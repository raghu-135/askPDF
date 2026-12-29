from runtime_protocol.deep_research_todo import (
    BROWSER_RESEARCHER_PROFILE_ID,
    COMPLETED_TODO_IMMUTABLE_PLAN_FIELD_NAMES,
    DEFAULT_BROWSER_REQUIRES_THREAD_CAPTURE,
    completed_todo_immutable_plan_fields,
    completed_todo_repair_snapshot,
    todo_requires_thread_capture,
)


def test_browser_profile_constants():
    assert BROWSER_RESEARCHER_PROFILE_ID == "browser_researcher"
    assert DEFAULT_BROWSER_REQUIRES_THREAD_CAPTURE is False


def test_todo_requires_thread_capture_strict_boolean():
    assert todo_requires_thread_capture({"requires_thread_capture": True}) is True
    assert todo_requires_thread_capture({"requires_thread_capture": False}) is False
    assert todo_requires_thread_capture({}) is False
    assert todo_requires_thread_capture({"requires_thread_capture": "yes"}) is False


def test_completed_todo_immutable_fields_include_capture_and_expectations():
    assert "requires_thread_capture" in COMPLETED_TODO_IMMUTABLE_PLAN_FIELD_NAMES
    assert "evidence_expectations" in COMPLETED_TODO_IMMUTABLE_PLAN_FIELD_NAMES
    fields = completed_todo_immutable_plan_fields({
        "profile_id": "browser_researcher",
        "requires_thread_capture": True,
        "evidence_expectations": ["capture"],
    })
    assert fields["requires_thread_capture"] is True
    assert fields["evidence_expectations"] == ["capture"]
    snapshot = completed_todo_repair_snapshot({"id": "t1", "status": "completed", **fields})
    assert snapshot["id"] == "t1"
    assert snapshot["requires_thread_capture"] is True