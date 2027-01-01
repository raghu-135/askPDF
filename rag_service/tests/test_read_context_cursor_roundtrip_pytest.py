import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from langgraph_runtime.models.deep_research import DeepResearchSubagentActionDecision
from runtime_protocol.read_context_cursor import encode_read_context_cursor
from runtime_protocol.read_context_request import ReadContextRequest


def _realistic_common() -> dict:
    return {
        "manifest_id": "12345678-1234-5678-9012-123456789abc",
        "generation": "g" * 32,
        "source_version": "s" * 64,
        "tokenizer_fingerprint": "BAAI/bge-m3",
        "token_budget": 8000,
        "segment_index": 0,
    }


@pytest.mark.asyncio
async def test_read_context_realistic_cursor_round_trip_mcp_subagent_and_continue(monkeypatch):
    from app.mcp import server as server_module
    from app.mcp.transport import InProcessMCPClient
    from app.services.document_pipeline import TokenCounter
    from app.tools.context import ToolInvocationContext
    from app.tools.retrieval_knowledge import read_context
    from runtime_protocol.read_context_pages import MAX_READ_CONTEXT_PAGES_SPAN

    token_budget = 80
    common = {**_realistic_common(), "token_budget": token_budget}
    pages_cursor = encode_read_context_cursor(
        **{**common, "segment_index": 4},
        read_mode="pages",
        document_id="doc-roundtrip",
        pages=list(range(1, MAX_READ_CONTEXT_PAGES_SPAN + 1)),
    )
    source_cursor = encode_read_context_cursor(
        **{**common, "segment_index": 2},
        read_mode="source",
        anchor_chunk_id="chunk-round",
        expansion="section",
    )

    for cursor, request_args in (
        (pages_cursor, {"document_id": "doc-roundtrip", "pages": "1-50", "token_budget": token_budget}),
        (source_cursor, {"source_id": "src_anchor", "token_budget": token_budget, "expansion": "section"}),
    ):
        DeepResearchSubagentActionDecision(action="tool", tool="read_context", cursor=cursor, **request_args)
        ReadContextRequest(cursor=cursor, **request_args)

    class FakeChunk:
        chunk_id = "chunk-round"
        chunk_order = 1
        page_start = 1
        page_end = 1
        body_text = " ".join(f"word{index}" for index in range(500))
        manifest_id = common["manifest_id"]
        file_hash = "doc-roundtrip"
        source_id = "src_anchor"
        section_id = None
        table_id = "src_anchor"
        metadata_json = {}
        sentence_ids = []

    class FakeManifest:
        manifest_id = common["manifest_id"]
        source_version = common["source_version"]
        chunking_fingerprint = "cfp"

    class FakeCanonical:
        status = "completed"
        generation = common["generation"]
        extraction_fingerprint = "ext"

    async def fake_scoped_files(context, *, requested=None, services=None, **kwargs):
        return {"doc-roundtrip": {"file_name": "paper.pdf"}}, {"doc-roundtrip"}

    async def fake_readiness(*_args, **_kwargs):
        return {"ready": True, "manifest": FakeManifest()}

    class FakeRepo:
        async def get(self, _file_hash):
            return FakeCanonical()

        async def get_chunks(self, *args, **kwargs):
            return [FakeChunk()]

        async def get_chunks_by_source_id(self, *args, **kwargs):
            return [FakeChunk()]

        async def get_manifest_by_id(self, _manifest_id):
            return FakeManifest()

    tokenizer = (
        SimpleNamespace(fingerprint=common["tokenizer_fingerprint"]),
        TokenCounter(
            count=lambda value: len(str(value).split()),
            split=lambda value, limit: [
                " ".join(str(value).split()[index : index + limit])
                for index in range(0, len(str(value).split()), max(1, limit))
            ],
        ),
    )

    monkeypatch.setattr("app.tools.retrieval_knowledge._scoped_files", fake_scoped_files)
    monkeypatch.setattr(
        "app.services.document_projection_service.evaluate_retrieval_readiness",
        fake_readiness,
    )
    monkeypatch.setattr("app.tools.retrieval_knowledge.get_canonical_document_repo", lambda: FakeRepo())
    monkeypatch.setattr("app.tools.retrieval_knowledge.resolve_embedding_tokenizer", lambda _m: tokenizer)
    monkeypatch.setattr("app.db.get_file_parsed_sentences", AsyncMock(return_value=None))

    monkeypatch.setattr(server_module, "persist_tool_audit", AsyncMock())
    monkeypatch.setattr(server_module, "run_cancel_requested", AsyncMock(return_value=False))
    client = InProcessMCPClient()
    await client.request("initialize", {"protocolVersion": "2025-06-18"})
    mcp_pages = await client.request(
        "tools/call",
        {
            "name": "read_context",
            "arguments": {
                "document_id": "doc-roundtrip",
                "pages": "1-50",
                "token_budget": 80,
                "cursor": pages_cursor,
            },
        },
    )
    assert mcp_pages["isError"] is False

    context = ToolInvocationContext(thread_id="thread-1", embedding_model="embed-model")
    continued_pages = await read_context(
        ReadContextRequest(
            document_id="doc-roundtrip",
            pages="1-50",
            token_budget=80,
            cursor=pages_cursor,
        ),
        context,
    )
    assert continued_pages.ok is True
    assert continued_pages.content

    continued_source = await read_context(
        ReadContextRequest(
            source_id="src_anchor",
            expansion="section",
            token_budget=token_budget,
            cursor=source_cursor,
        ),
        context,
    )
    assert continued_source.ok is True
    assert continued_source.content

    mcp_source = await client.request(
        "tools/call",
        {
            "name": "read_context",
            "arguments": {
                "source_id": "src_anchor",
                "expansion": "section",
                "token_budget": token_budget,
                "cursor": source_cursor,
            },
        },
    )
    assert mcp_source["isError"] is False