from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage

from langgraph_runtime.workflows.decision_nodes import parse_json_decision
from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.model_output_loop import invoke_with_model_output_validation
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_invalid import ModelOutputInvalid
from runtime_protocol.model_output_retry import (
    MODEL_OUTPUT_RETRIES_EXHAUSTED,
    is_model_output_validation_error,
    step_failure_from_model_output_error,
)


def test_is_model_output_validation_error_includes_model_output_invalid():
    assert is_model_output_validation_error(ModelOutputInvalid("bad")) is True
    assert is_model_output_validation_error(ValueError("bad")) is False


def test_parse_json_decision_raises_model_output_invalid_on_non_json():
    from types import SimpleNamespace

    with pytest.raises(ModelOutputInvalid):
        parse_json_decision(SimpleNamespace(content="not-json", additional_kwargs={}, response_metadata={}))


@pytest.mark.asyncio
async def test_nested_subagent_arguments_retry_then_pause(monkeypatch):
    calls = {"count": 0}

    async def invoke(_messages):
        calls["count"] += 1
        return {
            "content": json.dumps(
                {
                    "action": "tool",
                    "tool": "browser_navigate",
                    "arguments": {"url": "https://example.com"},
                }
            )
        }

    with pytest.raises(AgentRuntimeError) as error:
        await invoke_with_model_output_validation(
            state={},
            config={"configurable": {}},
            node=deep_research_nodes.DEEP_NODE_SUBAGENT,
            started=0.0,
            messages=[HumanMessage(content="pick a tool")],
            invoke=invoke,
            parse=lambda response: deep_research_nodes._parse_subagent_action(
                json.loads(response["content"]),
                ("browser_navigate",),
            ),
            validate=lambda _parsed: [],
            model_name="test",
            max_retries=1,
        )
    assert error.value.code == MODEL_OUTPUT_RETRIES_EXHAUSTED
    assert calls["count"] == 2


@pytest.mark.asyncio
async def test_bad_critic_json_retries_before_pause(monkeypatch):
    calls = {"count": 0}

    async def invoke(_messages):
        calls["count"] += 1
        return {"content": "not-json"}

    def parse(response):
        text = str(response.get("content") or "")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ModelOutputInvalid(str(exc)) from exc
        if not isinstance(parsed, dict):
            raise ModelOutputInvalid("critic output must be a JSON object")
        return parsed

    with pytest.raises(AgentRuntimeError):
        await invoke_with_model_output_validation(
            state={},
            config={"configurable": {}},
            node=deep_research_nodes.DEEP_NODE_CRITIC,
            started=0.0,
            messages=[HumanMessage(content="review")],
            invoke=invoke,
            parse=parse,
            validate=lambda parsed: [] if parsed.get("pass") in (True, False) else ["pass must be an explicit boolean"],
            model_name="test",
            max_retries=1,
        )
    assert calls["count"] == 2


@pytest.mark.asyncio
async def test_critic_invalid_object_retries_then_pause():
    calls = {"count": 0}

    async def invoke(_messages):
        calls["count"] += 1
        return {"content": json.dumps(["not", "an", "object"])}

    def _parse_critic(response):
        text = str(response.get("content") or "")
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ModelOutputInvalid("critic output must be a JSON object")
        return parsed

    with pytest.raises(AgentRuntimeError) as error:
        await invoke_with_model_output_validation(
            state={},
            config={"configurable": {}},
            node=deep_research_nodes.DEEP_NODE_CRITIC,
            started=0.0,
            messages=[HumanMessage(content="review")],
            invoke=invoke,
            parse=_parse_critic,
            validate=lambda _parsed: [],
            model_name="test",
            max_retries=0,
        )
    assert error.value.code == MODEL_OUTPUT_RETRIES_EXHAUSTED
    payload = step_failure_from_model_output_error(error.value, step_id=deep_research_nodes.DEEP_NODE_CRITIC)
    assert payload["task_controller_route"] == "pause"
