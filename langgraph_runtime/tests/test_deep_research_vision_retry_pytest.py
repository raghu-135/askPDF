from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.messages import HumanMessage

from langgraph_runtime.mcp_media_store import clear_mcp_image_store_for_tests, get_mcp_images, store_mcp_images
from langgraph_runtime.workflows.deep_research_nodes import _call_model, _vision_followup_messages
from runtime_protocol.mcp_media import strip_image_blocks_from_messages


class _null_context:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


@pytest.mark.asyncio
async def test_call_model_retries_without_images_on_vision_rejection():
    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": "see chart"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ]
        )
    ]
    state = {"llm_model": "vision-model", "agent_task_id": "task-1", "structured_output_strategy": "plain_text"}
    config = {"configurable": {"agent_run_id": "run-1", "caller_node": "deep_subagent"}}
    attempts = {"count": 0}
    mock_model = Mock()
    mock_model.ainvoke = AsyncMock(
        side_effect=[
            RuntimeError("Model does not support image input"),
            "ok",
        ]
    )
    attempts_list: list[dict] = []

    async def fake_invoke_llm(current_invoke, current_messages, **kwargs):
        attempts["count"] += 1
        if attempts["count"] == 2:
            assert all(
                not (
                    isinstance(message.content, list)
                    and any(
                        isinstance(block, dict) and block.get("type") == "image_url"
                        for block in message.content
                    )
                )
                for message in current_messages
            )
        return await current_invoke(current_messages)

    with patch("langgraph_runtime.workflows.deep_research_nodes.get_llm", return_value=mock_model), patch(
        "langgraph_runtime.workflows.deep_research_nodes.execution_model_client",
        return_value=Mock(),
    ), patch(
        "langgraph_runtime.workflows.deep_research_nodes._structured_output_strategy_for_model",
        return_value="plain_text",
    ), patch(
        "langgraph_runtime.workflows.deep_research_nodes.llm_retry_observer",
        return_value=(attempts_list, lambda _event: None),
    ), patch(
        "langgraph_runtime.workflows.deep_research_nodes.invoke_llm_for_node",
        new=AsyncMock(side_effect=fake_invoke_llm),
    ), patch(
        "langgraph_runtime.workflows.deep_research_nodes.services_from_config",
        return_value=type(
            "Services",
            (),
            {
                "consume_budget": AsyncMock(),
                "execution_span": lambda *a, **k: _null_context(),
                "cancellation": None,
            },
        )(),
    ), patch(
        "langgraph_runtime.workflows.deep_research_nodes.run_cancellable",
        new=AsyncMock(side_effect=lambda coro, *_a, **_k: coro),
    ), patch(
        "langgraph_runtime.workflows.deep_research_nodes._response_text",
        side_effect=lambda response, **kwargs: response if isinstance(response, str) else "",
    ):
        text, _meta = await _call_model(state, config, "deep_subagent", messages)

    assert attempts["count"] == 2
    assert text == "ok"
    stripped = strip_image_blocks_from_messages(messages)
    assert not any(
        isinstance(block, dict) and block.get("type") == "image_url"
        for block in (stripped[0].content if isinstance(stripped[0].content, list) else [])
    )


def test_vision_followup_messages_are_non_destructive():
    clear_mcp_image_store_for_tests()
    store_mcp_images(
        run_id="run-1",
        tool_call_id="tc-9",
        images=[{"data_base64": "img", "mime_type": "image/png", "meta": {"document_id": "doc", "page": 2}}],
    )
    normalized = {
        "content": "Rendered page",
        "trace": {"tool_call_id": "tc-9"},
    }
    state = {"agent_run_id": "run-1"}
    config = {"configurable": {"agent_run_id": "run-1"}}
    first = _vision_followup_messages(state, config, normalized)
    second = _vision_followup_messages(state, config, normalized)
    assert len(first) == 1 and len(second) == 1
    assert get_mcp_images(run_id="run-1", tool_call_id="tc-9")