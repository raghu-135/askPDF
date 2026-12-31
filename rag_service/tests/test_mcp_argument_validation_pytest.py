import pytest
from pydantic import ValidationError

from app.tools.contracts import ReadContextRequest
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