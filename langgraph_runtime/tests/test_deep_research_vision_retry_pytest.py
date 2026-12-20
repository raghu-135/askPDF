import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from langgraph_runtime.mcp_media_store import clear_mcp_image_store_for_tests, get_mcp_images, store_mcp_images
from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.deep_research_nodes import _call_model, _vision_followup_messages
import runtime_protocol.mcp_media as mcp_media
from runtime_protocol.mcp_media import (
    is_vision_unsupported_error,
    mark_runtime_vision_downgrade,
    runtime_vision_downgraded,
    strip_image_blocks_from_messages,
)


@pytest.fixture(autouse=True)
def _clear_runtime_vision_downgrades():
    mcp_media._RUNTIME_VISION_DOWNGRADES.clear()
    yield
    mcp_media._RUNTIME_VISION_DOWNGRADES.clear()


def test_deep_research_imports_mark_runtime_vision_downgrade():
    assert deep_research_nodes.mark_runtime_vision_downgrade is mark_runtime_vision_downgrade


def test_vision_rejection_classifier_and_strip_retry_path():
    exc = RuntimeError("Model does not support image input")
    assert is_vision_unsupported_error(exc)
    mark_runtime_vision_downgrade("vision-model")
    stripped = strip_image_blocks_from_messages(
        [
            type(
                "Msg",
                (),
                {
                    "content": [
                        {"type": "text", "text": "chart"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}},
                    ]
                },
            )()
        ]
    )
    assert stripped[0].content[0]["text"] == "chart"
    assert "removed from context" in stripped[0].content[-1]["text"]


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


@pytest.mark.asyncio
async def test_call_model_retries_after_vision_rejection(monkeypatch):
    attempts: list[list] = []

    async def ainvoke(messages):
        attempts.append(messages)
        if len(attempts) == 1:
            raise RuntimeError("Model does not support image input")
        return SimpleNamespace(content="ok")

    model = SimpleNamespace(ainvoke=ainvoke)

    class Span:
        async def __aenter__(self):
            return None

        async def __aexit__(self, *_args):
            return False

    services = SimpleNamespace(
        consume_budget=AsyncMock(),
        execution_span=lambda enabled=True: Span(),
        cancellation=None,
    )
    monkeypatch.setattr(deep_research_nodes, "get_llm", lambda *args, **kwargs: model)
    monkeypatch.setattr(deep_research_nodes, "execution_model_client", lambda _config: None)
    monkeypatch.setattr(deep_research_nodes, "services_from_config", lambda *_args, **_kwargs: services)
    monkeypatch.setattr(deep_research_nodes, "run_cancellable", lambda work, _token: work)

    async def invoke_direct(func, messages, **kwargs):
        return await func(messages)

    monkeypatch.setattr(deep_research_nodes, "invoke_llm_for_node", invoke_direct)
    from langchain_core.messages import HumanMessage

    messages = [
        HumanMessage(
            content=[
                {"type": "text", "text": "chart"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,x"},
                    "meta": {"document_id": "doc-1", "page": 2},
                },
            ],
        ),
    ]
    text, _metadata = await _call_model(
        {"llm_model": "vision-model", "agent_task_id": "task-1", "resolved_spec": {"config": {}}},
        {},
        "deep_research_subagent",
        messages,
        structured_output_strategy="plain_text",
        meter_research=False,
    )
    assert text == "ok"
    assert len(attempts) == 2
    assert runtime_vision_downgraded("vision-model")
    retry_blocks = attempts[1][0].content
    assert retry_blocks[0]["text"] == "chart"
    assert all(block.get("type") != "image_url" for block in retry_blocks)
    assert all("meta" not in block for block in retry_blocks)