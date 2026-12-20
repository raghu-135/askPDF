from types import SimpleNamespace

from app.mcp.transport import _result_dict
from runtime_protocol.mcp_media import (
    build_mcp_call_content,
    compact_message_images,
    extract_mcp_transport_content_blocks,
    is_vision_unsupported_error,
    pop_mcp_media_from_artifacts,
    strip_image_blocks_from_messages,
)


class _Msg:
    def __init__(self, content):
        self.content = content


def test_extract_mcp_transport_content_blocks_round_trip():
    text, images = extract_mcp_transport_content_blocks([
        {"type": "text", "text": "hello"},
        {"type": "image", "data": "abc123", "mimeType": "image/png"},
    ])
    assert text == "hello"
    assert images == [{"mime_type": "image/png", "data_base64": "abc123"}]
    blocks = build_mcp_call_content(text, images)
    assert blocks[0]["type"] == "text"
    assert blocks[1]["type"] == "image"


def test_pop_mcp_media_strips_large_blocks_from_artifacts():
    artifacts, images = pop_mcp_media_from_artifacts({
        "render": {"page": 2},
        "mcp_media_blocks": [{"data_base64": "png", "mime_type": "image/png"}],
        "mcp_media": [{"page": 2}],
    })
    assert "mcp_media_blocks" not in artifacts
    assert images[0]["data_base64"] == "png"


def test_compact_message_images_keeps_latest_only():
    messages = [
        _Msg([
            {"type": "text", "text": "old"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,old"}},
        ]),
        _Msg("plain"),
        _Msg([{"type": "image_url", "image_url": {"url": "data:image/png;base64,new"}}]),
    ]
    compacted = compact_message_images(messages, keep_last=1)
    assert len(compacted) == 3
    assert isinstance(compacted[0].content, list)
    assert compacted[0].content[0]["text"] == "old"
    assert "removed from context" in compacted[0].content[-1]["text"]


def test_strip_image_blocks_from_messages():
    messages = [
        _Msg([{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "data:x"}}]),
    ]
    stripped = strip_image_blocks_from_messages(messages)
    assert isinstance(stripped[0].content, list)
    assert stripped[0].content[0] == {"type": "text", "text": "a"}
    assert "removed from context" in stripped[0].content[1]["text"]


def test_is_vision_unsupported_error_matches_provider_message():
    assert is_vision_unsupported_error(RuntimeError("Model does not support image input"))
    assert not is_vision_unsupported_error(RuntimeError("timeout"))
    assert not is_vision_unsupported_error(RuntimeError("Failed to parse image metadata in request"))


def test_compact_message_images_preserves_text_blocks():
    messages = [
        _Msg([
            {"type": "text", "text": "keep-me"},
            {"type": "image_url", "image_url": {"url": "data:x", "meta": {"document_id": "d1", "page": 3}}},
        ]),
        _Msg([{"type": "image_url", "image_url": {"url": "data:y", "meta": {"document_id": "d1", "page": 4}}}]),
    ]
    compacted = compact_message_images(messages, keep_last=1)
    assert isinstance(compacted[0].content, list)
    assert compacted[0].content[0]["text"] == "keep-me"
    assert "document_id=d1" in compacted[0].content[-1]["text"]


def test_result_dict_preserves_image_content_blocks():
    result = SimpleNamespace(
        structuredContent={
            "ok": True,
            "content": "Rendered page",
            "sources": [],
            "artifacts": {"render": {"page": 1}},
            "warnings": [],
            "error": None,
            "metrics": {},
            "trace": {},
        },
        content=[
            SimpleNamespace(type="text", text="Rendered page"),
            SimpleNamespace(type="image", data="abc", mimeType="image/png"),
        ],
        isError=False,
    )
    payload = _result_dict(result)
    text, images = extract_mcp_transport_content_blocks(payload["content"])
    assert text == "Rendered page"
    assert images[0]["data_base64"] == "abc"