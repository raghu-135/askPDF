import base64

from runtime_protocol.mcp_media import (
    build_mcp_call_content,
    compact_message_images,
    extract_mcp_transport_content_blocks,
    is_vision_unsupported_error,
    minimal_probe_png_data_uri,
    pop_mcp_media_from_artifacts,
    sanitize_messages_for_provider,
    strip_image_blocks_from_messages,
)


def test_minimal_probe_png_is_32_by_32():
    uri = minimal_probe_png_data_uri()
    assert uri.startswith("data:image/png;base64,")
    raw = base64.b64decode(uri.split(",", 1)[1])
    # PNG IHDR width/height are big-endian at bytes 16:24
    assert int.from_bytes(raw[16:20], "big") == 32
    assert int.from_bytes(raw[20:24], "big") == 32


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
        _Msg([{"type": "text", "text": "old"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,old"}}]),
        _Msg("plain"),
        _Msg([{"type": "image_url", "image_url": {"url": "data:image/png;base64,new"}}]),
    ]
    compacted = compact_message_images(messages, keep_last=1)
    assert len(compacted) == 3
    assert isinstance(compacted[0].content, list)
    assert compacted[0].content[0]["text"] == "old"
    assert "removed from context" in compacted[0].content[-1]["text"]


def test_is_vision_unsupported_error_matches_provider_message():
    assert is_vision_unsupported_error(RuntimeError("Model does not support image input"))
    assert not is_vision_unsupported_error(RuntimeError("timeout"))


def test_compact_and_strip_support_dict_messages_and_multimodal_envelopes():
    dict_messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "old"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,old"}, "meta": {"page": 1}},
            ],
        },
        {
            "role": "tool",
            "content": {
                "_multimodal": True,
                "text_summary": "rendered",
                "content": [
                    {"type": "text", "text": "tool text"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,new"}},
                ],
            },
        },
    ]
    compacted = compact_message_images(dict_messages, keep_last=1)
    assert "removed from context" in compacted[0]["content"][-1]["text"]
    assert compacted[1]["content"]["content"][0]["text"] == "tool text"
    stripped = strip_image_blocks_from_messages(compacted)
    assert stripped[1]["content"]["content"][-1]["type"] == "text"


def test_sanitize_messages_for_provider_removes_meta_keys():
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,x", "meta": {"page": 2}},
                    "meta": {"document_id": "doc"},
                },
            ],
        },
    ]
    sanitized = sanitize_messages_for_provider(messages)
    block = sanitized[0]["content"][0]
    assert "meta" not in block
    assert "meta" not in block["image_url"]