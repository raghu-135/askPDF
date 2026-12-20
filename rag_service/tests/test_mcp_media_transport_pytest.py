from types import SimpleNamespace

from app.mcp.transport import _result_dict
from runtime_protocol.mcp_media import extract_mcp_transport_content_blocks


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