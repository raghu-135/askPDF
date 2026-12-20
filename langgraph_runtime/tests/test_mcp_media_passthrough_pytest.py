from langgraph_runtime.mcp_media_store import (
    clear_mcp_image_store_for_tests,
    clear_mcp_images_for_run,
    clear_mcp_images_for_tool_calls,
    get_mcp_images,
    pop_mcp_images,
    store_mcp_images,
)
from runtime_protocol.mcp_media import strip_image_blocks_from_messages


class _Msg:
    def __init__(self, content):
        self.content = content


def test_mcp_image_store_round_trip():
    clear_mcp_image_store_for_tests()
    store_mcp_images(run_id="run-1", tool_call_id="tc-1", images=[{"data_base64": "img", "mime_type": "image/png"}])
    images = pop_mcp_images(run_id="run-1", tool_call_id="tc-1")
    assert images[0]["data_base64"] == "img"
    assert pop_mcp_images(run_id="run-1", tool_call_id="tc-1") == []


def test_get_mcp_images_is_non_destructive_and_clear_run_removes_entries():
    clear_mcp_image_store_for_tests()
    store_mcp_images(run_id="run-2", tool_call_id="tc-2", images=[{"data_base64": "img2", "mime_type": "image/png"}])
    assert get_mcp_images(run_id="run-2", tool_call_id="tc-2")
    assert get_mcp_images(run_id="run-2", tool_call_id="tc-2")
    clear_mcp_images_for_run("run-2")
    assert get_mcp_images(run_id="run-2", tool_call_id="tc-2") == []


def test_clear_mcp_images_for_tool_calls_preserves_sibling_subagent_images():
    clear_mcp_image_store_for_tests()
    store_mcp_images(run_id="shared-run", tool_call_id="tc-a", images=[{"data_base64": "a", "mime_type": "image/png"}])
    store_mcp_images(run_id="shared-run", tool_call_id="tc-b", images=[{"data_base64": "b", "mime_type": "image/png"}])
    clear_mcp_images_for_tool_calls("shared-run", ["tc-a"])
    assert get_mcp_images(run_id="shared-run", tool_call_id="tc-a") == []
    assert get_mcp_images(run_id="shared-run", tool_call_id="tc-b")[0]["data_base64"] == "b"


def test_strip_image_blocks_from_messages_replaces_with_placeholder():
    messages = [
        _Msg([{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}}]),
    ]
    stripped = strip_image_blocks_from_messages(messages)
    assert isinstance(stripped[0].content, list)
    assert stripped[0].content[0]["text"] == "see"
    assert "removed from context" in stripped[0].content[-1]["text"]