import json
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.tools.contracts import ReadContextRequest
from runtime_protocol.mcp_tool_errors import TOOL_ARGUMENTS_INVALID
from runtime_protocol.tool_contract import ToolResult, validate_tool_result_payload, MAX_TOOL_RESULT_STRING_LENGTH


def test_read_context_request_rejects_source_id_and_pages_together():
    with pytest.raises(ValidationError, match="source_id or pages"):
        ReadContextRequest(source_id="src_a", pages="1", document_id="doc-1")


def test_read_context_rejects_full_expansion():
    with pytest.raises(ValidationError):
        ReadContextRequest(source_id="src_a", expansion="full")  # type: ignore[arg-type]


def test_tool_result_payload_rejects_oversized_content():
    with pytest.raises(ValueError, match="maximum length"):
        validate_tool_result_payload(
            ToolResult(
                content="y" * (MAX_TOOL_RESULT_STRING_LENGTH + 1),
                trace={"tool_name": "read_context"},
            ).model_dump(mode="json"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments,message_fragment",
    [
        ({"source_id": "src_a", "pages": "1", "document_id": "doc-1"}, "source_id or pages"),
        ({"document_id": "doc-1", "pages": "1", "cursor": "1"}, "continuation token"),
        ({}, "source_id or pages"),
        ({"source_id": "src_a", "expansion": "full"}, "chunk"),
    ],
)
async def test_mcp_read_context_invalid_arguments_return_serializable_tool_arguments_invalid(
    monkeypatch, arguments, message_fragment,
):
    from app.mcp import server as server_module
    from app.mcp.transport import InProcessMCPClient

    monkeypatch.setattr(server_module, "persist_tool_audit", AsyncMock())
    monkeypatch.setattr(server_module, "run_cancel_requested", AsyncMock(return_value=False))

    client = InProcessMCPClient()
    await client.request("initialize", {"protocolVersion": "2025-06-18"})
    result = await client.request(
        "tools/call",
        {"name": "read_context", "arguments": arguments},
    )
    assert result["isError"] is True
    structured = result["structuredContent"]
    assert isinstance(structured, dict)
    json.dumps(structured)
    assert structured["error"]["code"] == TOOL_ARGUMENTS_INVALID
    assert message_fragment.casefold() in str(structured.get("content") or "").casefold()
    validation_errors = (structured.get("artifacts") or {}).get("validation_errors")
    if validation_errors is not None:
        json.dumps(validation_errors)