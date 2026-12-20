import pytest

from langgraph_runtime.mcp_media_store import clear_mcp_image_store_for_tests, get_mcp_images, store_mcp_images
from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.deep_research_nodes import _vision_followup_messages
from runtime_protocol.mcp_media import (
    is_vision_unsupported_error,
    mark_runtime_vision_downgrade,
    strip_image_blocks_from_messages,
)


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