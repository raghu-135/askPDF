from __future__ import annotations

from langgraph_runtime.workflows.deep_research_execution import TodoRecord
from langgraph_runtime.workflows.deep_research_nodes import _todo_payload
from runtime_protocol.deep_research_todo import runtime_task_todo_state_dict


def test_todo_payload_roundtrip_preserves_evidence_expectations():
    todo = TodoRecord.from_mapping({
        "id": "todo-1",
        "title": "Read PDF",
        "description": "Gather chunks",
        "completion_criteria": "Citations present",
        "status": "completed",
        "profile_id": "document_researcher",
        "evidence_expectations": ["chunk_citations"],
        "requires_thread_capture": False,
    })
    payload = _todo_payload(todo)
    assert payload["evidence_expectations"] == ["chunk_citations"]
    restored = TodoRecord.from_mapping(payload)
    assert restored.evidence_expectations == ["chunk_citations"]
    assert runtime_task_todo_state_dict(restored)["evidence_expectations"] == ["chunk_citations"]