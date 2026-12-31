from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from langgraph_runtime.mcp_client import _decode_result, classify_mcp_failure
from runtime_protocol.mcp_tool_errors import TOOL_ARGUMENTS_INVALID, structured_tool_argument_error
from runtime_protocol.tool_contract import ToolResult, validate_tool_result_payload, MAX_TOOL_RESULT_STRING_LENGTH


def test_decode_result_maps_structured_tool_argument_errors():
    structured = structured_tool_argument_error(
        tool_name="read_context",
        message="Provide exactly one of source_id or pages, not both",
    )
    result = SimpleNamespace(
        structuredContent=structured,
        isError=True,
        content=[],
    )
    payload = _decode_result("read_context", result, "")
    assert payload["ok"] is False
    assert payload["error"]["code"] == TOOL_ARGUMENTS_INVALID
    assert payload["error"]["retryable"] is True
    assert "Provide exactly one of source_id or pages" in payload["content"]


def test_decode_result_rejects_non_boolean_is_error():
    result = SimpleNamespace(structuredContent={"ok": True}, isError="yes", content=[])
    with pytest.raises(ValueError, match="non-boolean isError"):
        _decode_result("read_context", result, "")


def test_decode_result_protocol_error_without_structured_content():
    text = "Input validation error: 'full' is not one of ['chunk', 'section', 'table']"
    result = SimpleNamespace(structuredContent=None, isError=True, content=[])
    payload = _decode_result("read_context", result, text)
    assert payload["error"]["code"] == "mcp_protocol_error"


def test_classify_mcp_failure_marks_pydantic_validation_as_protocol():
    exc = ValidationError.from_exception_data("ReadContextRequest", [])
    category, retryable = classify_mcp_failure(exc)
    assert category == "protocol"
    assert retryable is False


def test_transport_protocol_failure_stays_infrastructure():
    category, retryable = classify_mcp_failure(ConnectionError("connection reset"))
    assert category == "connection"
    assert retryable is True


def test_tool_result_validates_instead_of_clamping_oversized_content():
    oversized = ToolResult(
        content="x" * (MAX_TOOL_RESULT_STRING_LENGTH + 500),
        trace={"tool_name": "read_context"},
    ).model_dump(mode="json")
    with pytest.raises(ValueError, match="maximum length"):
        validate_tool_result_payload(oversized)


def test_subagent_action_rejects_read_context_source_id_and_pages():
    from langgraph_runtime.workflows.deep_research_nodes import _parse_subagent_action

    with pytest.raises(ValidationError, match="source_id or pages"):
        _parse_subagent_action(
            {
                "action": "tool",
                "tool": "read_context",
                "source_id": "src_a",
                "pages": "1",
            },
            ("read_context",),
        )


def test_subagent_action_rejects_invalid_read_context_expansion_enum():
    from langgraph_runtime.models.deep_research import DeepResearchSubagentActionDecision

    with pytest.raises(ValidationError):
        DeepResearchSubagentActionDecision(
            action="tool",
            tool="read_context",
            source_id="src_a",
            expansion="full",  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_empty_answer_uses_model_output_retry(monkeypatch):
    from langgraph_runtime.workflows.answer_nodes import answer_from_context_node
    from langgraph_runtime.workflows.enums import WorkflowNodeType
    from runtime_protocol.model_output_retry import MODEL_OUTPUT_RETRIES_EXHAUSTED
    from runtime_protocol.errors import RuntimeError as AgentRuntimeError

    calls = {"count": 0}

    async def fake_synthesize(*_args, **kwargs):
        calls["count"] += 1
        return {
            "answer": "",
            "response": SimpleNamespace(content=""),
            "reasoning": "",
            "reasoning_available": False,
            "reasoning_format": "none",
            "retry_attempts": [],
            "normalized": {"answer": "", "reasoning": "", "reasoning_available": False, "reasoning_format": "none"},
        }

    monkeypatch.setenv("MODEL_OUTPUT_MAX_RETRIES", "1")
    monkeypatch.setattr("langgraph_runtime.workflows.answer_nodes.synthesize_with_canvas_publish", fake_synthesize)
    monkeypatch.setattr("langgraph_runtime.workflows.answer_nodes._get_llm", lambda *_a, **_k: object())
    monkeypatch.setattr(
        "langgraph_runtime.workflows.answer_nodes.build_final_answer_messages",
        lambda *_a, **_k: {"system": "s", "human": "h"},
    )
    monkeypatch.setattr(
        "langgraph_runtime.workflows.answer_nodes.final_context_from_state",
        lambda *_a, **_k: ("ctx", "state"),
    )

    state = {"llm_model": "test/model", "question": "q", "route": "direct", "workflow_id": "auto_rag_agent"}
    config = {"configurable": {"agent_run_id": "run-1"}}

    with pytest.raises(AgentRuntimeError) as error:
        await answer_from_context_node(state, config, node_name=WorkflowNodeType.ANSWER_REVISER.value)
    assert error.value.code == MODEL_OUTPUT_RETRIES_EXHAUSTED
    assert "empty answer" in str(error.value).casefold()
    assert calls["count"] == 2


def test_router_read_timeout_projects_seconds():
    from runtime_protocol.model_errors import user_facing_model_error

    exc = httpx.ReadTimeout("read timed out", request=httpx.Request("POST", "http://example/v1/chat"))
    exc.timeout = 600
    payload = user_facing_model_error(str(exc), exc=exc)
    assert payload["code"] == "llm_request_timeout"
    assert "600" in payload["safe_message"]
    assert "timed out" in payload["safe_message"].casefold()