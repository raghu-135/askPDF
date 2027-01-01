from runtime_protocol.read_context_cursor import (
    READ_CONTEXT_CURSOR_MAX_LENGTH,
    decode_read_context_cursor,
    encode_read_context_cursor,
)
from runtime_protocol.read_context_pages import MAX_READ_CONTEXT_PAGES_SPAN
from runtime_protocol.read_context_request import ReadContextRequest


def _realistic_common() -> dict:
    return {
        "manifest_id": "12345678-1234-5678-9012-123456789abc",
        "generation": "g" * 32,
        "source_version": "s" * 64,
        "tokenizer_fingerprint": "BAAI/bge-m3",
        "token_budget": 8000,
        "segment_index": 12,
    }


def test_worst_case_cursors_fit_shared_schema_limit():
    pages_cursor = encode_read_context_cursor(
        **_realistic_common(),
        read_mode="pages",
        document_id="doc-" + "x" * 248,
        pages=list(range(1, MAX_READ_CONTEXT_PAGES_SPAN + 1)),
    )
    source_cursor = encode_read_context_cursor(
        **_realistic_common(),
        read_mode="source",
        anchor_chunk_id="chunk-" + "y" * 24,
        expansion="section",
    )
    assert len(pages_cursor) <= READ_CONTEXT_CURSOR_MAX_LENGTH
    assert len(source_cursor) <= READ_CONTEXT_CURSOR_MAX_LENGTH
    ReadContextRequest(
        document_id="doc-1",
        pages="1-50",
        cursor=pages_cursor,
    )
    ReadContextRequest(source_id="src_1", cursor=source_cursor)


def test_encode_decode_round_trip_source_and_pages_modes():
    pages = encode_read_context_cursor(
        **_realistic_common(),
        read_mode="pages",
        document_id="doc-abc",
        pages=list(range(1, 51)),
    )
    pages_payload = decode_read_context_cursor(pages)
    assert pages_payload["read_mode"] == "pages"
    assert pages_payload["pages"] == list(range(1, 51))

    source = encode_read_context_cursor(
        **_realistic_common(),
        read_mode="source",
        anchor_chunk_id="chunk-abc",
        expansion="table",
    )
    source_payload = decode_read_context_cursor(source)
    assert source_payload["anchor_chunk_id"] == "chunk-abc"
    assert source_payload["expansion"] == "table"