from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage
from pydantic import ValidationError

from langgraph_runtime.models.deep_research import DeepResearchSubagentActionDecision
from langgraph_runtime.models.retry import is_retryable_model_error
from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.model_output_loop import invoke_with_model_output_validation
from langgraph_runtime.workflows.structured_model_output import raise_if_structured_response_invalid
from langgraph_runtime.workflows import runtime_invocation
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_invalid import ModelOutputInvalid
from runtime_protocol.model_output_retry import MODEL_OUTPUT_RETRIES_EXHAUSTED


def _invalid_both_targets_payload() -> dict:
    return {
        "action": "tool",
        "tool": "read_context",
        "source_id": "src_a",
        "pages": "1",
        "document_id": "doc-1",
    }


def _structured_parse_validation_error() -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        DeepResearchSubagentActionDecision.model_validate(_invalid_both_targets_payload())
    return caught.value


@pytest.mark.asyncio
async def test_call_model_structured_validation_raises_model_output_invalid(monkeypatch):
    parsing_error = _structured_parse_validation_error()
    structured = SimpleNamespace(
        ainvoke=AsyncMock(
            return_value={
                "raw": SimpleNamespace(content=json.dumps(_invalid_both_targets_payload())),
                "parsed": None,
                "parsing_error": parsing_error,
            }
        )
    )
    model = SimpleNamespace(
        with_structured_output=lambda *args, **kwargs: structured,
        ainvoke=AsyncMock(),
    )

    class Span:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *_args):
            return False

    services = SimpleNamespace(
        consume_budget=AsyncMock(),
        execution_span=lambda enabled=True: Span(),
        cancellation=SimpleNamespace(requested=lambda: False),
    )
    monkeypatch.setattr(deep_research_nodes, "get_llm", lambda *args, **kwargs: model)
    monkeypatch.setattr(deep_research_nodes, "execution_model_client", lambda _config: None)
    monkeypatch.setattr(deep_research_nodes, "services_from_config", lambda *_args, **_kwargs: services)
    monkeypatch.setattr(deep_research_nodes, "run_cancellable", lambda work, _token: work)

    async def invoke_passthrough(func, messages, **kwargs):
        return await func(messages)

    monkeypatch.setattr(deep_research_nodes, "invoke_llm_for_node", invoke_passthrough)

    with pytest.raises(ModelOutputInvalid, match="source_id or pages"):
        await deep_research_nodes._call_model(
            {"llm_model": "openai/gpt-4.1-mini", "agent_task_id": "task-1"},
            {},
            deep_research_nodes.DEEP_NODE_SUBAGENT,
            [HumanMessage(content="choose")],
            structured_schema=DeepResearchSubagentActionDecision,
            structured_output_strategy="provider_json_schema",
            meter_research=False,
        )


@pytest.mark.asyncio
async def test_subagent_action_retry_loop_feeds_validation_and_succeeds():
    calls = {"count": 0}

    async def invoke(_messages):
        calls["count"] += 1
        if calls["count"] == 1:
            raise ModelOutputInvalid("Provide exactly one of source_id or pages, not both")
        return {
            "content": json.dumps(
                {"action": "tool", "tool": "read_context", "source_id": "src_a", "token_budget": 2000}
            )
        }

    async def invoke_llm(func, messages, **kwargs):
        return await func(messages)

    decision, _, _, trace = await invoke_with_model_output_validation(
        state={},
        config={"configurable": {}},
        node=deep_research_nodes.DEEP_NODE_SUBAGENT,
        started=0.0,
        messages=[HumanMessage(content="pick tool")],
        invoke=invoke,
        parse=lambda response: deep_research_nodes._parse_subagent_action(
            json.loads(response["content"]),
            ("read_context",),
        ),
        validate=lambda _parsed: [],
        model_name="test",
        max_retries=2,
    )
    assert decision.source_id == "src_a"
    assert calls["count"] == 2
    assert trace.attempts[0].validation_errors


@pytest.mark.asyncio
async def test_subagent_action_budget_exhaustion_pause_includes_attempts():
    async def invoke(_messages):
        raise ModelOutputInvalid("Provide exactly one of source_id or pages, not both")

    with pytest.raises(AgentRuntimeError) as error:
        await invoke_with_model_output_validation(
            state={},
            config={"configurable": {}},
            node=deep_research_nodes.DEEP_NODE_SUBAGENT,
            started=0.0,
            messages=[HumanMessage(content="pick tool")],
            invoke=invoke,
            parse=lambda response: deep_research_nodes._parse_subagent_action(
                json.loads(response["content"]),
                ("read_context",),
            ),
            validate=lambda _parsed: [],
            model_name="test",
            max_retries=0,
        )
    assert error.value.code == MODEL_OUTPUT_RETRIES_EXHAUSTED
    attempts = error.value.details.get("model_output_retry", {}).get("attempts")
    assert isinstance(attempts, list) and attempts


def test_retry_classifier_ignores_status_like_substrings_in_messages():
    retryable, _ = is_retryable_model_error("saw error code 900 in documentation")
    assert retryable is False


@pytest.mark.asyncio
async def test_invoke_llm_structured_validation_retries_without_llm_failed(monkeypatch):
    attempts = {"llm_invoke": 0, "failed_events": 0}
    valid_payload = {
        "action": "tool",
        "tool": "read_context",
        "source_id": "src_a",
        "token_budget": 2000,
    }
    parsing_error = _structured_parse_validation_error()

    async def structured_ainvoke(_messages):
        attempts["llm_invoke"] += 1
        if attempts["llm_invoke"] == 1:
            return {
                "raw": SimpleNamespace(content=json.dumps(_invalid_both_targets_payload())),
                "parsed": None,
                "parsing_error": parsing_error,
            }
        return {
            "raw": SimpleNamespace(content=json.dumps(valid_payload)),
            "parsed": DeepResearchSubagentActionDecision.model_validate(valid_payload),
            "parsing_error": None,
        }

    async def track_emit(_config, event_type, payload):
        if event_type == "llm.failed":
            attempts["failed_events"] += 1

    monkeypatch.setattr(runtime_invocation, "_emit_progress_event", track_emit)

    async def invoke(messages):
        return await runtime_invocation.invoke_llm_for_node(
            structured_ainvoke,
            messages,
            state={},
            config={"configurable": {}},
            node=deep_research_nodes.DEEP_NODE_SUBAGENT,
            started=0.0,
            retry_observer=lambda _entry: None,
            retry_attempts=[],
            model_name="test-model",
        )

    def parse_structured(response):
        raise_if_structured_response_invalid(response)
        parsed = response.get("parsed")
        if parsed is None:
            raise ModelOutputInvalid("structured output missing parsed payload")
        return parsed

    decision, _response, _transport_attempts, trace = await invoke_with_model_output_validation(
        state={},
        config={"configurable": {}},
        node=deep_research_nodes.DEEP_NODE_SUBAGENT,
        started=0.0,
        messages=[HumanMessage(content="pick tool")],
        invoke=invoke,
        parse=parse_structured,
        validate=lambda _parsed: [],
        model_name="test-model",
        max_retries=2,
    )
    assert decision.source_id == "src_a"
    assert attempts["llm_invoke"] == 2
    assert attempts["failed_events"] == 0
    assert len(trace.attempts) >= 2


def test_subagent_schema_accepts_cursor_only_read_context():
    from runtime_protocol.read_context_cursor import encode_read_context_cursor

    cursor = encode_read_context_cursor(
        manifest_id="12345678-1234-5678-9012-123456789abc",
        generation="g" * 32,
        source_version="s" * 64,
        token_budget=500,
        tokenizer_fingerprint="BAAI/bge-m3",
        segment_index=1,
        read_mode="source",
        anchor_chunk_id="chunk-1",
        expansion="chunk",
    )
    DeepResearchSubagentActionDecision.model_validate(
        {"action": "tool", "tool": "read_context", "cursor": cursor, "token_budget": 500}
    )


def test_parallel_runtime_retryable_uses_exception_not_string():
    import httpx
    from langgraph_runtime.workflows.parallel_runtime import parallel_retryable_error

    exc = httpx.ReadTimeout("timed out")
    assert parallel_retryable_error(exc) is True