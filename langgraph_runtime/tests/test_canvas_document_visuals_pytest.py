from unittest.mock import AsyncMock

import pytest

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
            "page_count": 3,
            "visual_assets": [{"asset_id": "pic-1", "kind": "figure", "page": 1, "caption": "Chart"}],
        }
    ])
    assert "Document visual assets" in text
    assert "pic-1" in text
    assert "a" * 32 in text


def test_canvas_prompt_sections_includes_visual_assets_when_present():
    state = {
        "document_visual_inspection": [
            {
                "document_id": "c" * 32,
                "page_count": 2,
                "visual_assets": [],
            }
        ],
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
    assert state["document_visual_inspection"][0]["visual_assets"][0]["asset_id"] == "t-1"


@pytest.mark.asyncio
async def test_ensure_canvas_document_visuals_degrades_when_inspect_disabled():
    state = {
        "allowed_tool_ids": ["research_canvas_publish"],
        "pre_fetch_bundle": {"documents": [{"file_hash": "e" * 32}]},
    }
    await ensure_canvas_document_visuals_in_state(state, {}, node="synthesizer")
    assert state["document_visual_inspection"] == []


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
async def test_ensure_canvas_document_visuals_uses_real_caller_node_contract(monkeypatch):
    """Regression: synthesizer must pass tool_config_for_node caller-node validation."""
    state = {
        "allowed_tool_ids": [
            ToolContractId.DOCUMENT_INSPECTION.value,
            "research_canvas_publish",
        ],
        "agent_run_id": "run-contract-test",
        "pre_fetch_bundle": {"documents": [{"file_hash": "a" * 32}]},
    }

    async def fake_invoke(tool_name, tool_input, **_kwargs):
        return {
            "ok": True,
            "artifacts": {"page_count": 1, "visual_assets": []},
        }

    monkeypatch.setattr(
        "langgraph_runtime.workflows.canvas_document_visuals.invoke_tool_for_node",
        AsyncMock(side_effect=fake_invoke),
    )

    await ensure_canvas_document_visuals_in_state(state, {"configurable": {}}, node="synthesizer")
    assert isinstance(state.get("document_visual_inspection"), list)
    assert state["document_visual_inspection"][0]["document_id"] == "a" * 32