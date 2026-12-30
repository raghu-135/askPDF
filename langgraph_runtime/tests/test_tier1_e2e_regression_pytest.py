import hashlib
from unittest.mock import AsyncMock, patch

import pytest

from langgraph_runtime.router_runtime import _terminal_run_status, _seed_runtime_artifacts_from_request
from langgraph_runtime.workflows.answer_nodes import answer_from_context_node, finalizer_node
from langgraph_runtime.workflows.deep_research_execution import RuntimeExecutionServices
from runtime_protocol.evidence_manifest import manifest_citation_id_set
from runtime_protocol.research_gaps import canvas_draft_grounded_in_manifest
from langgraph_runtime.workflows.deep_research_nodes import (
    _browser_thread_capture_succeeded,
    _build_subagent_tool_input,
    _should_persist_tool_output,
)
from langgraph_runtime.models.deep_research import DeepResearchSubagentActionDecision
from langgraph_runtime.workflows.enums import WorkflowNodeType
from runtime_protocol.evidence_manifest import SUBAGENT_RESULT_SUMMARY_MAX_CHARS, truncate_subagent_summary


def test_should_persist_tool_output_small_pdf_payload():
    small = {"ok": True, "content": "short retrieval", "sources": [{"source_id": "src_1"}]}
    assert _should_persist_tool_output(small) is True
    failed = {"ok": False, "content": "err", "sources": []}
    assert _should_persist_tool_output(failed) is False


def test_read_context_token_budget_invalid_raises():
    decision = DeepResearchSubagentActionDecision.model_construct(
        action="tool",
        tool="read_context",
        token_budget=20000,
        document_id="doc-1",
    )
    with pytest.raises(Exception):
        _build_subagent_tool_input(decision, "read_context", "q")


def test_summary_over_limit_raises():
    from runtime_protocol.evidence_manifest import SubagentSummaryTooLarge

    with pytest.raises(SubagentSummaryTooLarge):
        truncate_subagent_summary("a" * 20_000)


def test_browser_capture_required_detection():
    assert _browser_thread_capture_succeeded(
        [{"trace": {"tool_name": "browser_save_to_thread"}, "ok": True, "sources": [{"file_hash": "abc"}]}],
    )


def test_todo_requires_thread_capture_from_structured_field():
    from runtime_protocol.deep_research_todo import todo_requires_thread_capture

    assert todo_requires_thread_capture({"requires_thread_capture": True}) is True
    assert todo_requires_thread_capture({"title": "save to thread capture"}) is False




@pytest.mark.asyncio
async def test_finalizer_empty_answer_not_completed_success():
    state = {
        "question": "Q",
        "final_answer": "",
        "clarification_options": None,
    }
    result = await finalizer_node(state, {"configurable": {}})
    assert result.get("agent_error", {}).get("code") == "answer_empty"


def test_terminal_run_status_failed_when_agent_error_present():
    assert _terminal_run_status({"agent_error": {"code": "answer_empty"}}) == "failed"


@pytest.mark.asyncio
async def test_assemble_context_and_report_contents_small_tool_output():
    content = "Retrieved paragraph about widgets."
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    artifact_id = f"runtime:{digest[:24]}"
    file_hash = "f" * 32
    state = {
        "agent_run_id": "run-1",
        "task_todos": [{"id": "t1", "status": "completed", "artifact_ids": [artifact_id], "result_summary": "done"}],
        "runtime_artifacts": [{
            "artifact_id": artifact_id,
            "id": artifact_id,
            "kind": "tool_output",
            "content": content,
            "sha256": digest,
            "byte_size": len(content.encode("utf-8")),
            "source_refs": {
                "sources": [{"source_id": f"src_{file_hash}", "file_hash": file_hash, "chunk_id": "c-12"}],
            },
        }],
        "runtime_artifact_manifest": [],
    }
    services = RuntimeExecutionServices(
        todos=None,
        artifacts=None,
        budgets=None,
        cancellation=type("C", (), {"requested": lambda self: False})(),
        events=None,
        memory=None,
        state=state,
    )
    context = await services.assemble_artifact_context(compact=lambda x: x)
    reports, _ = await services.report_contents(context)
    assert any("widgets" in report for report in reports)
    cite_ids = manifest_citation_id_set(context["task_evidence_manifest"])
    doc_cite = f"doc:{file_hash}:c-12"
    assert doc_cite in cite_ids
    draft = {"operation": "create", "title": "T", "source": f'Fact <Cite id="{doc_cite}"/>'}
    assert canvas_draft_grounded_in_manifest(draft, context["task_evidence_manifest"]) is True


def test_seed_runtime_artifacts_from_request_carries_source_refs():
    from types import SimpleNamespace

    file_hash = "a" * 32
    req = SimpleNamespace(
        runtime_artifact_manifest=[
            {
                "id": "product-art-1",
                "kind": "tool_output",
                "sha256": "abc",
                "byte_size": 4,
                "source_refs": {"sources": [{"source_id": f"src_{file_hash}", "file_hash": file_hash, "chunk_id": "c-1"}]},
            },
        ],
        runtime_artifact_contents={"product-art-1": "body"},
    )
    seeded = _seed_runtime_artifacts_from_request(req)
    assert seeded[0]["content"] == "body"
    assert seeded[0]["source_refs"]["sources"][0]["chunk_id"] == "c-1"