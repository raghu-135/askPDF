import pytest
from pydantic import ValidationError

from app.tools.contracts import ReadContextRequest
from runtime_protocol.tool_contract import ToolResult, clamp_tool_result_for_transport, MAX_TOOL_RESULT_STRING_LENGTH


def test_read_context_request_rejects_source_id_and_pages_together():
    with pytest.raises(ValidationError, match="source_id or pages"):
        ReadContextRequest(source_id="src_a", pages="1", document_id="doc-1")


def test_read_context_coerces_full_expansion_alias_at_handler_boundary():
    request = ReadContextRequest(source_id="src_a", expansion="full")  # type: ignore[arg-type]
    assert request.expansion == "section"


def test_tool_result_clamp_never_exceeds_transport_limit():
    payload = ToolResult(
        content="y" * (MAX_TOOL_RESULT_STRING_LENGTH + 250),
        trace={"tool_name": "read_context"},
    ).to_payload()
    assert len(payload["content"]) <= MAX_TOOL_RESULT_STRING_LENGTH