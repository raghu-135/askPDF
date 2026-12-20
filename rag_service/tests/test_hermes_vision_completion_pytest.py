from types import SimpleNamespace

import pytest

from hermes_runtime.hermes_pinned_patch.vision_completion import (
    invoke_api_call_with_vision_retry,
    prepare_api_messages,
    record_hermes_image_rejecting_model,
)
import runtime_protocol.mcp_media as mcp_media
from runtime_protocol.mcp_media import runtime_vision_downgraded


@pytest.fixture(autouse=True)
def _clear_runtime_vision_downgrades():
    mcp_media._RUNTIME_VISION_DOWNGRADES.clear()
    yield
    mcp_media._RUNTIME_VISION_DOWNGRADES.clear()


def test_prepare_api_messages_compacts_openai_style_dict_messages():
    agent = SimpleNamespace(model="vision-model")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,one"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,two"}},
            ],
        },
    ]
    prepared = prepare_api_messages(agent, messages)
    assert "removed from context" in prepared[0]["content"][-1]["text"]
    assert prepared[1]["content"][0]["image_url"]["url"].endswith("two")
    assert "meta" not in prepared[1]["content"][0]


def test_invoke_api_call_with_vision_retry_strips_and_retries_once():
    agent = SimpleNamespace(model="vision-model", provider="custom")
    calls: list[list] = []

    def call(_agent, api_kwargs):
        calls.append(api_kwargs.get("messages"))
        if len(calls) == 1:
            raise RuntimeError("Model does not support image input")
        return {"ok": True}

    with_image = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "chart"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}},
            ],
        },
    ]
    outcome = invoke_api_call_with_vision_retry(
        agent,
        {"messages": with_image},
        call=call,
    )
    assert outcome == {"ok": True}
    assert len(calls) == 2
    assert runtime_vision_downgraded("vision-model")
    assert "custom:vision-model" in agent._image_rejecting_models
    assert calls[1][0]["content"][0]["text"] == "chart"
    assert all(block.get("type") != "image_url" for block in calls[1][0]["content"])


def test_invoke_streaming_api_call_with_vision_retry_strips_multimodal_envelope():
    agent = SimpleNamespace(model="stream-model", provider="custom")
    calls: list[list] = []
    delta_events: list[str] = []

    def streaming_call(_agent, api_kwargs, *, on_first_delta=None):
        calls.append(api_kwargs.get("messages"))
        if on_first_delta is not None:
            delta_events.append("registered")
        if len(calls) == 1:
            raise RuntimeError("Model does not support image input")
        return SimpleNamespace(content="stream-ok")

    multimodal = [
        {
            "role": "tool",
            "content": {
                "_multimodal": True,
                "text_summary": "Rendered PDF page",
                "content": [
                    {"type": "text", "text": "page summary"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,page"}},
                ],
            },
        },
    ]
    outcome = invoke_api_call_with_vision_retry(
        agent,
        {"messages": multimodal},
        call=streaming_call,
        on_first_delta=lambda: delta_events.append("fired"),
    )
    assert outcome.content == "stream-ok"
    assert len(calls) == 2
    assert runtime_vision_downgraded("stream-model")
    retry_envelope = calls[1][0]["content"]
    assert retry_envelope["_multimodal"] is True
    retry_blocks = retry_envelope["content"]
    assert retry_blocks[0]["text"] == "page summary"
    assert all(block.get("type") != "image_url" for block in retry_blocks)
    assert any("removed from context" in block.get("text", "") for block in retry_blocks if block.get("type") == "text")


def test_record_hermes_image_rejecting_model_creates_set():
    agent = SimpleNamespace(provider="openrouter", model="text-only")
    record_hermes_image_rejecting_model(agent)
    assert "openrouter:text-only" in agent._image_rejecting_models