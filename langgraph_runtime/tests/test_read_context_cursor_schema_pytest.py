"""LangGraph subagent schema accepts realistic read_context continuation cursors."""

from langgraph_runtime.models.deep_research import DeepResearchSubagentActionDecision
from runtime_protocol.read_context_cursor import encode_read_context_cursor
from runtime_protocol.read_context_pages import MAX_READ_CONTEXT_PAGES_SPAN
from runtime_protocol.read_context_request import ReadContextRequest


def _realistic_common(*, token_budget: int) -> dict:
    return {
        "manifest_id": "12345678-1234-5678-9012-123456789abc",
        "generation": "g" * 32,
        "source_version": "s" * 64,
        "tokenizer_fingerprint": "BAAI/bge-m3",
        "token_budget": token_budget,
        "segment_index": 0,
    }


def test_read_context_subagent_accepts_worst_case_realistic_cursors():
    token_budget = 80
    common = _realistic_common(token_budget=token_budget)
    pages_cursor = encode_read_context_cursor(
        **{**common, "segment_index": 4},
        read_mode="pages",
        document_id="doc-roundtrip",
        pages=list(range(1, MAX_READ_CONTEXT_PAGES_SPAN + 1)),
    )
    source_cursor = encode_read_context_cursor(
        **{**common, "segment_index": 2},
        read_mode="source",
        anchor_chunk_id="c" * 32,
        expansion="section",
    )
    for cursor, request_args in (
        (pages_cursor, {"document_id": "doc-roundtrip", "pages": "1-50", "token_budget": token_budget}),
        (source_cursor, {"source_id": "src_anchor", "token_budget": token_budget, "expansion": "section"}),
    ):
        DeepResearchSubagentActionDecision(action="tool", tool="read_context", cursor=cursor, **request_args)
        ReadContextRequest(cursor=cursor, **request_args)