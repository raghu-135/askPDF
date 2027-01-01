import pytest

from runtime_protocol.read_context_cursor import encode_read_context_cursor
from runtime_protocol.read_context_request import (
    ReadContextRequest,
    split_read_context_continuation,
)
from runtime_protocol.read_context_pages import MAX_READ_CONTEXT_PAGES_SPAN


def _common() -> dict:
    return {
        "manifest_id": "12345678-1234-5678-9012-123456789abc",
        "generation": "g" * 32,
        "source_version": "s" * 64,
        "tokenizer_fingerprint": "BAAI/bge-m3",
        "token_budget": 8000,
        "segment_index": 3,
    }


def test_cursor_only_request_passes_validation():
    pages_cursor = encode_read_context_cursor(
        **_common(),
        read_mode="pages",
        document_id="doc-1",
        pages=list(range(1, MAX_READ_CONTEXT_PAGES_SPAN + 1)),
    )
    ReadContextRequest(cursor=pages_cursor, token_budget=8000)
    source_cursor = encode_read_context_cursor(
        **_common(),
        read_mode="source",
        anchor_chunk_id="chunk-abc",
        expansion="section",
    )
    ReadContextRequest(cursor=source_cursor)


def test_cursor_combined_with_target_rejected():
    pages_cursor = encode_read_context_cursor(
        **_common(),
        read_mode="pages",
        document_id="doc-1",
        pages=[1, 2],
    )
    with pytest.raises(ValueError, match="only cursor"):
        ReadContextRequest(document_id="doc-1", pages="1-2", cursor=pages_cursor)
    with pytest.raises(ValueError, match="only cursor"):
        ReadContextRequest(source_id="src-1", cursor=pages_cursor)


def test_split_expands_cursor_into_pages_target():
    pages_cursor = encode_read_context_cursor(
        **_common(),
        read_mode="pages",
        document_id="doc-abc",
        pages=[8, 9, 10],
    )
    request = ReadContextRequest(cursor=pages_cursor, token_budget=4000)
    expanded, continuation = split_read_context_continuation(request)
    assert continuation == pages_cursor
    assert expanded.cursor is None
    assert expanded.document_id == "doc-abc"
    assert expanded.pages == "8-10"
    assert expanded.token_budget == 4000


def test_split_expands_cursor_into_source_target():
    source_cursor = encode_read_context_cursor(
        **_common(),
        read_mode="source",
        anchor_chunk_id="chunk-xyz",
        expansion="table",
    )
    request = ReadContextRequest(cursor=source_cursor)
    expanded, continuation = split_read_context_continuation(request)
    assert continuation == source_cursor
    assert expanded.source_id == "chunk-xyz"
    assert expanded.expansion == "table"