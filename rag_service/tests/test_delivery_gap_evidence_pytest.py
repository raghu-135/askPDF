from types import SimpleNamespace

import pytest

from app.services.agent_task_presentation import merge_delivery_evidence_into_gap_context
from runtime_protocol.research_gaps import augment_task_delivery_gaps
@pytest.mark.asyncio
async def test_merge_delivery_evidence_uses_mcp_tool_audit_for_document_manifest(monkeypatch):
    file_hash = "a" * 32
    persist_shaped_manifest = [
        {
            "id": "runtime:deadbeefcafe",
            "kind": "tool_output",
            "sha256": "abc",
            "byte_size": 128,
            "provenance": {"tool_name": "search_knowledge", "profile_id": "document_researcher"},
            "source_refs": {
                "sources": [
                    {
                        "source_id": f"src_{file_hash}",
                        "file_hash": file_hash,
                        "file_name": "zephyr.pdf",
                        "chunk_id": "c-1",
                    },
                ],
            },
        },
    ]
    task = SimpleNamespace(id="task-1", thread_id="thread-1", workflow_id="deep_research_agent", config_json={})
    run = SimpleNamespace(
        id="run-1",
        run_metadata_json={
            "projection": {
                "runtime_result": {
                    "task_evidence_manifest": persist_shaped_manifest,
                    "runtime_task_result": {"text": "Grounded summary."},
                    "tool_events": [],
                },
            },
        },
    )

    async def fake_list_refs(_thread_id, _task_ids):
        return {"task-1": [{"id": "canvas-1", "title": "Report"}]}

    monkeypatch.setattr(
        "app.services.agent_task_research_canvases.list_research_canvas_refs_for_task_ids",
        fake_list_refs,
    )

    context = await merge_delivery_evidence_into_gap_context(
        {
            "workflow_id": "deep_research_agent",
            "objective": "compare in a canvas",
            "runtime_task_result": {"text": "Grounded summary."},
        },
        task=task,
        run=run,
    )

    gaps = augment_task_delivery_gaps(
        context,
        ["research_canvas_unpublished: Required research canvas was not published for this run."],
    )
    joined = "\n".join(gaps)
    assert "document_read_failed" not in joined
    assert "research_canvas_unpublished" not in joined
    assert context.get("task_canvas_published") is True


def test_result_review_after_retry_uses_runtime_task_result_text():
    file_hash = "d" * 32
    persist_shaped_manifest = [
        {
            "id": "runtime:retryrun01",
            "kind": "tool_output",
            "provenance": {"tool_name": "search_knowledge"},
            "source_refs": {
                "sources": [{"source_id": f"src_{file_hash}", "file_hash": file_hash, "chunk_id": "c-2"}],
            },
        },
    ]
    result = {
        "workflow_id": "deep_research_agent",
        "objective": "build a comparison canvas",
        "task_canvas_published": True,
        "task_evidence_manifest": persist_shaped_manifest,
        "runtime_task_result": {"text": "Revised answer after retry_with_input."},
        "result_review_context": [{"followup_input": "focus on methodology"}],
    }
    gaps = augment_task_delivery_gaps(result, [])
    assert "document_read_failed" not in "\n".join(gaps)