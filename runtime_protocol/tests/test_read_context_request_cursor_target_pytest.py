import pytest

from runtime_protocol.read_context_cursor import encode_read_context_cursor
from runtime_protocol.read_context_request import (
    ReadContextToolArguments,
    materialize_read_context_request,
)
from runtime_protocol.read_context_pages import MAX_READ_CONTEXT_PAGES_SPAN


def _common(*, token_budget: int = 8000, segment_index: int = 3) -> dict:
    return {
        "manifest_id": "12345678-1234-5678-9012-123456789abc",
        "generation": "g" * 32,
        "source_version": "s" * 64,
        "tokenizer_fingerprint": "BAAI/bge-m3",
        "token_budget": token_budget,
        "segment_index": segment_index,
    }


def test_cursor_only_request_passes_validation():
    pages_cursor = encode_read_context_cursor(
        **_common(),
        read_mode="pages",
        document_id="doc-1",
        pages=list(range(1, MAX_READ_CONTEXT_PAGES_SPAN + 1)),
    )
    ReadContextToolArguments(cursor=pages_cursor)
    source_cursor = encode_read_context_cursor(
        **_common(),
        read_mode="source",
        source_id="sec_main",
        anchor_chunk_id="chunk-abc",
        expansion="section",
    )
    ReadContextToolArguments(cursor=source_cursor)


def test_cursor_combined_with_target_or_budget_rejected():
    pages_cursor = encode_read_context_cursor(
        **_common(token_budget=80),
        read_mode="pages",
        document_id="doc-1",
        pages=[1, 2],
    )
    with pytest.raises(ValueError, match="only"):
        ReadContextToolArguments(document_id="doc-1", pages="1-2", cursor=pages_cursor)
    with pytest.raises(ValueError, match="only"):
        ReadContextToolArguments(cursor=pages_cursor, token_budget=80)


def test_materialize_uses_cursor_token_budget_not_wire_default():
    pages_cursor = encode_read_context_cursor(
        **_common(token_budget=80, segment_index=2),
        read_mode="pages",
        document_id="doc-abc",
        pages=[8, 9, 10],
    )
    request, continuation = materialize_read_context_request(
        ReadContextToolArguments(cursor=pages_cursor)
    )
    assert continuation == pages_cursor
    assert request.token_budget == 80
    assert request.document_id == "doc-abc"
    assert request.pages == "8-10"


def test_materialize_section_source_from_cursor():
    source_cursor = encode_read_context_cursor(
        **_common(token_budget=120),
        read_mode="source",
        source_id="sec_intro",
        anchor_chunk_id="chunk-xyz",
        expansion="section",
    )
    request, continuation = materialize_read_context_request(
        ReadContextToolArguments(cursor=source_cursor)
    )
    assert continuation == source_cursor
    assert request.source_id == "sec_intro"
    assert request.expansion == "section"
    assert request.token_budget == 120
