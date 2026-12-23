from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from langgraph_runtime.adapter import _canonical_task_quality
from langgraph_runtime.workflows.answer_nodes import answer_from_context_node
from langgraph_runtime.workflows.enums import ToolContractId, WorkflowNodeType
from langgraph_runtime.agent.tool_registry import validate_tool_call_allowed
from langgraph_runtime.workflows.canvas_citation_menu import canvas_prompt_sections
from langgraph_runtime.workflows.canvas_document_visuals import (
    document_visual_section_from_state,
    ensure_canvas_document_visuals_in_state,
    format_document_visual_section,
    thread_document_ids,
)
from langgraph_runtime.workflows.enums import ToolContractId, ToolName


def test_thread_document_ids_from_prefetch_bundle():
    state = {
        "pre_fetch_bundle": {
            "documents": [
                {"file_hash": "a" * 32, "file_name": "A.pdf"},
                {"file_hash": "b" * 32, "file_name": "B.pdf"},
            ]
        }
    }
    assert thread_document_ids(state) == ["a" * 32, "b" * 32]


def test_format_document_visual_section_renders_json():
    text = format_document_visual_section([
        {
            "document_id": "a" * 32,
            "status": "ok",
            "page_count": 3,
            "visual_assets": [{"asset_id": "pic-1", "kind": "figure", "page": 1, "caption": "Chart"}],
        }
    ])
    assert "Document visual assets" in text
    assert "pic-1" in text
    assert "a" * 32 in text


def test_canvas_prompt_sections_includes_visual_assets_when_present():
    state = {
        "document_visual_inspection": {
            "attempted": True,
            "records": [
                {
                    "document_id": "c" * 32,
                    "status": "ok",
                    "page_count": 2,
                    "visual_assets": [],
                }
            ],
        },
        "evidence_packets": [],
    }
    combined = canvas_prompt_sections(state)
    assert "Document visual assets" in combined
    assert document_visual_section_from_state(state) in combined


@pytest.mark.asyncio
async def test_ensure_canvas_document_visuals_fetches_inspect_document(monkeypatch):
    state = {
        "allowed_tool_ids": [ToolContractId.DOCUMENT_INSPECTION.value, "research_canvas_publish"],
        "pre_fetch_bundle": {"documents": [{"file_hash": "d" * 32}]},
    }

    async def fake_invoke(tool_name, tool_input, **_kwargs):
        assert tool_name == "inspect_document"
        assert tool_input["document_id"] == "d" * 32
        return {
            "ok": True,
            "artifacts": {
                "readiness": "ready",
                "page_count": 5,
                "visual_assets": [{"asset_id": "t-1", "kind": "table", "page": 2, "caption": ""}],
            },
        }

    monkeypatch.setattr(
        "langgraph_runtime.workflows.canvas_document_visuals.invoke_tool_for_node",
        AsyncMock(side_effect=fake_invoke),
    )
    monkeypatch.setattr(
        "langgraph_runtime.workflows.canvas_document_visuals.tool_config_for_node",
        lambda *args, **kwargs: {},
    )

    await ensure_canvas_document_visuals_in_state(state, {}, node="synthesizer")
    record = state["document_visual_inspection"]["records"][0]
    assert record["status"] == "ok"
    assert record["visual_assets"][0]["asset_id"] == "t-1"


@pytest.mark.asyncio
async def test_ensure_canvas_document_visuals_records_failure_gap(monkeypatch):
    state = {
        "allowed_tool_ids": [ToolContractId.DOCUMENT_INSPECTION.value, "research_canvas_publish"],
        "pre_fetch_bundle": {"documents": [{"file_hash": "e" * 32}]},
    }
    monkeypatch.setattr(
        "langgraph_runtime.workflows.canvas_document_visuals.invoke_tool_for_node",
        AsyncMock(side_effect=RuntimeError("boom")),
    )
    monkeypatch.setattr(
        "langgraph_runtime.workflows.canvas_document_visuals.tool_config_for_node",
        lambda *args, **kwargs: {},
    )
    await ensure_canvas_document_visuals_in_state(state, {}, node="synthesizer")
    assert state["document_visual_inspection"]["records"][0]["status"] == "failed"
    assert any(
        str(gap).startswith("document_visual_prefetch_failed:")
        for gap in state.get("task_result_gaps") or []
    )


@pytest.mark.asyncio
async def test_ensure_canvas_document_visuals_unavailable_when_inspect_disabled():
    state = {
        "allowed_tool_ids": ["research_canvas_publish"],
        "pre_fetch_bundle": {"documents": [{"file_hash": "e" * 32}]},
    }
    await ensure_canvas_document_visuals_in_state(state, {}, node="synthesizer")
    assert state["document_visual_inspection"]["attempted"] is True
    assert state["document_visual_inspection"]["records"][0]["status"] == "unavailable"
    assert any(
        gap.startswith("document_visual_inspection_unavailable:")
        for gap in state.get("task_result_gaps") or []
    )


@pytest.mark.asyncio
async def test_canvas_emit_off_skips_attempt():
    state = {
        "allowed_tool_ids": [ToolContractId.DOCUMENT_INSPECTION.value],
        "pre_fetch_bundle": {"documents": [{"file_hash": "f" * 32}]},
    }
    await ensure_canvas_document_visuals_in_state(state, {}, node="synthesizer")
    assert state["document_visual_inspection"]["attempted"] is False
    assert state.get("task_result_gaps") in (None, [])


@pytest.mark.parametrize(
    "node",
    [
        "synthesizer",
        "direct_answer",
        "answer_reviser",
        "deep_task_synthesizer",
        "finalizer",
    ],
)
def test_inspect_document_allowed_from_canvas_synthesis_nodes(node: str):
    validate_tool_call_allowed(ToolName.INSPECT_DOCUMENT.value, node)
    validate_tool_call_allowed("view_pdf_page", node)


@pytest.mark.asyncio
async def test_answer_from_context_node_return_includes_visual_prefetch_gap(monkeypatch):
    doc_hash = "g" * 32

    async def fake_synthesize(*_args, **_kwargs):
        return {
            "answer": "Grounded answer.",
            "reasoning": "",
            "reasoning_available": False,
            "reasoning_format": "none",
            "response": SimpleNamespace(),
            "retry_attempts": 0,
            "published": False,
            "publish_tool_calls": 0,
        }

    monkeypatch.setattr(
        "langgraph_runtime.workflows.answer_nodes.synthesize_with_canvas_publish",
        fake_synthesize,
    )
    monkeypatch.setattr("langgraph_runtime.workflows.answer_nodes._get_llm", lambda *_a, **_k: object())
    monkeypatch.setattr(
        "langgraph_runtime.workflows.canvas_document_visuals.invoke_tool_for_node",
        AsyncMock(side_effect=RuntimeError("inspect failed")),
    )
    monkeypatch.setattr(
        "langgraph_runtime.workflows.canvas_document_visuals.tool_config_for_node",
        lambda *_a, **_k: {},
    )

    state = {
        "workflow_id": "router_rag_agent",
        "question": "Summarize the chart.",
        "llm_model": "openai/gpt-4.1-nano",
        "allowed_tool_ids": ["research_canvas_publish", ToolContractId.DOCUMENT_INSPECTION.value],
        "pre_fetch_bundle": {"documents": [{"file_hash": doc_hash}]},
        "document_sources": [{"file_hash": doc_hash}],
        "evidence_packets": [
            {
                "id": "retrieval_worker:1",
                "source_ids": [f"doc:{doc_hash}:1"],
                "content": "Revenue grew.",
            }
        ],
        "evidence": "Revenue grew.",
    }
    config = {"configurable": {"langgraph_node": WorkflowNodeType.SYNTHESIZER.value}}
    result = await answer_from_context_node(state, config, node_name=WorkflowNodeType.SYNTHESIZER.value)
    assert result["document_visual_inspection"]["records"][0]["status"] == "failed"
    assert any(
        gap.startswith("document_visual_prefetch_failed:")
        for gap in result.get("task_result_gaps") or []
    )


def test_canonical_task_quality_includes_visual_gap():
    warnings, gaps = _canonical_task_quality({
        "document_visual_inspection": {
            "attempted": True,
            "canvas_emit_enabled": True,
            "document_inspection_enabled": True,
            "records": [{
                "document_id": "a" * 32,
                "status": "failed",
                "code": "document_visual_prefetch_failed",
                "message": "x",
                "visual_assets": [],
            }],
        },
    })
    assert any(gap.startswith("document_visual_prefetch_failed:") for gap in gaps)
    assert any(w.get("code") == "document_visual_prefetch_failed" for w in warnings)