from langgraph_runtime.mcp_media_store import clear_mcp_image_store_for_tests, pop_mcp_images, store_mcp_images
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


def test_strip_image_blocks_from_messages_replaces_with_placeholder():
    messages = [
        _Msg([{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}}]),
    ]
    stripped = strip_image_blocks_from_messages(messages)
    assert isinstance(stripped[0].content, str)
    assert "removed from context" in stripped[0].content