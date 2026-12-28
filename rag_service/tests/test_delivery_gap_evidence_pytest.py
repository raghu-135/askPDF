from types import SimpleNamespace

import pytest

from app.services.agent_task_presentation import merge_delivery_evidence_into_gap_context
from runtime_protocol.research_gaps import augment_task_delivery_gaps


@pytest.mark.asyncio
async def test_merge_delivery_evidence_uses_mcp_tool_audit_for_document_manifest(monkeypatch):
    task = SimpleNamespace(id="task-1", thread_id="thread-1", workflow_id="deep_research_agent", config_json={})
    run = SimpleNamespace(
        id="run-1",
        run_metadata_json={
            "projection": {
                "runtime_result": {
                    "task_evidence_manifest": [
                        {
                            "id": "call-1",
                            "kind": "tool_output",
                            "tool_name": "search_knowledge",
                            "source_id": "doc:" + "a" * 32 + ":c-1",
                        },
                    ],
                    "tool_events": [],
                },
            },
        },
    )
    run_event = SimpleNamespace(
        kind="tool.completed",
        payload_json={
            "tool_name": "search_knowledge",
            "tool_call_id": "call-1",
            "ok": True,
            "result_count": 2,
        },
    )

    async def fake_list_refs(_thread_id, _task_ids):
        return {"task-1": [{"id": "canvas-1", "title": "Report"}]}

    monkeypatch.setattr(
        "app.services.agent_task_research_canvases.list_research_canvas_refs_for_task_ids",
        fake_list_refs,
    )

    context = await merge_delivery_evidence_into_gap_context(
        {"workflow_id": "deep_research_agent", "final_answer": "summary"},
        task=task,
        run=run,
        artifacts=[],
        run_events=[run_event],
    )

    gaps = augment_task_delivery_gaps(
        context,
        ["research_canvas_unpublished: Required research canvas was not published for this run."],
    )
    joined = "\n".join(gaps)
    assert "document_read_failed" not in joined
    assert "research_canvas_unpublished" not in joined
    assert context.get("task_canvas_published") is True