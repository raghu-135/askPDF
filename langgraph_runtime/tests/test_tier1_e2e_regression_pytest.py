from unittest.mock import AsyncMock, patch

import pytest

from langgraph_runtime.workflows.answer_nodes import answer_from_context_node, finalizer_node
from langgraph_runtime.workflows.deep_research_nodes import (
    _browser_thread_capture_succeeded,
    _should_persist_tool_output,
    _subagent_tool_input_or_observation,
)
from langgraph_runtime.models.deep_research import DeepResearchSubagentActionDecision
from langgraph_runtime.workflows.enums import WorkflowNodeType
from runtime_protocol.evidence_manifest import SUBAGENT_RESULT_SUMMARY_MAX_CHARS, truncate_subagent_summary


def test_should_persist_tool_output_small_pdf_payload():
    small = {"ok": True, "content": "short retrieval", "sources": [{"source_id": "src_1"}]}
    assert _should_persist_tool_output(small) is True
    failed = {"ok": False, "content": "err", "sources": []}
    assert _should_persist_tool_output(failed) is False


def test_token_budget_out_of_range_returns_observation_not_exception():
    decision = DeepResearchSubagentActionDecision.model_construct(
        action="tool",
        tool="read_context",
        token_budget=20000,
        document_id="doc-1",
    )
    tool_input, obs = _subagent_tool_input_or_observation(decision, "read_context", "q")
    assert tool_input is None
    assert obs is not None
    assert obs.get("ok") is False


def test_summary_truncation_constant():
    assert len(truncate_subagent_summary("a" * 20_000)) == SUBAGENT_RESULT_SUMMARY_MAX_CHARS


def test_browser_capture_required_detection():
    assert _browser_thread_capture_succeeded(
        [{"trace": {"tool_name": "browser_save_to_thread"}, "ok": True, "sources": [{"file_hash": "abc"}]}],
    )


@pytest.mark.asyncio
async def test_answer_reviser_preserves_previous_answer_when_model_empty():
    state = {
        "llm_model": "test-model",
        "question": "Q?",
        "final_answer": "Prior grounded answer.",
        "context_window": 8192,
        "workflow_id": "hermes_rag_agent",
        "route": "direct",
        "evidence": "context",
        "allowed_tool_ids": [],
    }
    empty_publish = {
        "answer": "",
        "response": None,
        "published": False,
        "reasoning": "",
        "reasoning_available": False,
        "reasoning_format": "none",
        "retry_attempts": 0,
        "model_calls": 1,
        "model_tokens": 0,
        "publish_tool_calls": 0,
        "response_chars": 0,
        "content_empty": True,
        "finish_reason": "stop",
    }
    with (
        patch("langgraph_runtime.workflows.answer_nodes._get_llm", return_value=object()),
        patch(
            "langgraph_runtime.workflows.answer_nodes.synthesize_with_canvas_publish",
            new=AsyncMock(side_effect=[empty_publish, empty_publish]),
        ),
    ):
        update = await answer_from_context_node(
            state,
            {"configurable": {}},
            node_name=WorkflowNodeType.ANSWER_REVISER.value,
        )
    assert update["final_answer"] == "Prior grounded answer."
    assert update.get("answer_revision_empty") is True


@pytest.mark.asyncio
async def test_finalizer_empty_answer_not_completed_success():
    state = {
        "question": "Q",
        "final_answer": "",
        "clarification_options": None,
    }
    result = await finalizer_node(state, {"configurable": {}})
    assert result.get("agent_error", {}).get("code") == "answer_empty"