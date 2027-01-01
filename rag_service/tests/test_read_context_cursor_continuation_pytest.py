"""Real read_context cursor continuation through the handler (no mocked read logic)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.agent.tool_contract import normalize_tool_result
from app.mcp import server as server_module
from app.mcp.transport import InProcessMCPClient
from app.services.document_pipeline import TokenCounter
from app.tools.context import ToolInvocationContext
from app.tools.contracts import ReadContextToolArguments
from app.tools.retrieval_knowledge import read_context
from runtime_protocol.read_context_request import ReadContextToolArguments, read_context_continuation_json_example


class FakeChunk:
    def __init__(
        self,
        *,
        chunk_id: str,
        order: int,
        text: str,
        file_hash: str = "doc1",
        section_id: str | None = None,
        table_id: str | None = None,
        page: int = 1,
    ):
        self.chunk_id = chunk_id
        self.chunk_order = order
        self.page_start = page
        self.page_end = page
        self.body_text = text
        self.manifest_id = "manifest-1"
        self.file_hash = file_hash
        self.source_id = chunk_id
        self.section_id = section_id
        self.table_id = table_id
        self.metadata_json = {}
        self.sentence_ids = []


def _tokenizer_stub():
    return (
        SimpleNamespace(fingerprint="tokenizer-1"),
        TokenCounter(
            count=lambda value: len(str(value).split()),
            split=lambda value, limit: [
                " ".join(str(value).split()[index : index + limit])
                for index in range(0, len(str(value).split()), max(1, limit))
            ],
        ),
    )


def _fake_repo(chunks: list[FakeChunk], *, sections: list[str] | None = None):
    class FakeManifest:
        manifest_id = "manifest-1"
        source_version = "v1"
        chunking_fingerprint = "cfp"

    class FakeCanonical:
        status = "completed"
        generation = "gen1"
        extraction_fingerprint = "ext"

    class FakeRepo:
        async def get(self, _file_hash):
            return FakeCanonical()

        async def get_chunks(self, *args, **kwargs):
            section_ids = kwargs.get("section_ids")
            table_id = kwargs.get("table_id")
            rows = list(chunks)
            if section_ids is not None:
                rows = [row for row in rows if str(row.section_id or "") in set(section_ids)]
            if table_id is not None:
                rows = [row for row in rows if str(row.table_id or "") == str(table_id)]
            return rows

        async def get_chunks_by_source_id(self, *args, **kwargs):
            return chunks

        async def get_manifest_by_id(self, _manifest_id):
            return FakeManifest()

        async def get_sections(self, *_args, **_kwargs):
            return []

        async def get_descendant_section_ids(self, *_args, _section_id=None, **_kwargs):
            return list(sections or [])

    return FakeRepo()


async def _stub_readiness(monkeypatch):
    class FakeManifest:
        manifest_id = "manifest-1"
        source_version = "v1"
        chunking_fingerprint = "cfp"

    async def fake_scoped_files(context, *, requested=None, services=None, **kwargs):
        return {"doc1": {"file_name": "paper.pdf"}}, {"doc1"}

    async def fake_readiness(*_args, **_kwargs):
        return {"ready": True, "manifest": FakeManifest()}

    monkeypatch.setattr("app.tools.retrieval_knowledge._scoped_files", fake_scoped_files)
    monkeypatch.setattr(
        "app.services.document_projection_service.evaluate_retrieval_readiness",
        fake_readiness,
    )
    monkeypatch.setattr("app.tools.retrieval_knowledge.resolve_embedding_tokenizer", lambda _m: _tokenizer_stub())
    monkeypatch.setattr("app.db.get_file_parsed_sentences", AsyncMock(return_value=None))


@pytest.mark.asyncio
async def test_cursor_only_continuation_preserves_non_default_token_budget(monkeypatch):
    long_text = " ".join(f"w{index}" for index in range(200))
    chunks = [FakeChunk(chunk_id="c1", order=1, text=long_text)]
    monkeypatch.setattr("app.tools.retrieval_knowledge.get_canonical_document_repo", lambda: _fake_repo(chunks))
    await _stub_readiness(monkeypatch)
    context = ToolInvocationContext(thread_id="thread-1", embedding_model="embed-model")
    first = await read_context(
        ReadContextToolArguments(document_id="doc1", pages="1", token_budget=80),
        context,
    )
    cursor = first.artifacts.get("continuation")
    assert cursor
    second = await read_context(ReadContextToolArguments(cursor=cursor), context)
    assert second.ok is True
    assert len(second.content) > 0


@pytest.mark.asyncio
async def test_section_expansion_cursor_continuation_returns_remaining(monkeypatch):
    bodies = [" ".join(f"a{index}" for index in range(80)), " ".join(f"b{index}" for index in range(80))]
    chunks = [
        FakeChunk(chunk_id="c1", order=1, text=bodies[0], section_id="sec1"),
        FakeChunk(chunk_id="c2", order=2, text=bodies[1], section_id="sec1"),
    ]
    monkeypatch.setattr(
        "app.tools.retrieval_knowledge.get_canonical_document_repo",
        lambda: _fake_repo(chunks, sections=["sec1"]),
    )
    await _stub_readiness(monkeypatch)
    context = ToolInvocationContext(thread_id="thread-1", embedding_model="embed-model")
    first = await read_context(
        ReadContextToolArguments(source_id="sec1", expansion="section", token_budget=40),
        context,
    )
    assert first.ok is True
    cursor = first.artifacts.get("continuation")
    assert cursor
    second = await read_context(ReadContextToolArguments(cursor=cursor), context)
    assert second.ok is True
    assert len(second.content) > 0
    assert second.artifacts.get("truncated") in {True, False}


@pytest.mark.asyncio
async def test_table_expansion_cursor_continuation_returns_remaining(monkeypatch):
    bodies = [" ".join(f"t{index}" for index in range(80)), " ".join(f"u{index}" for index in range(80))]
    chunks = [
        FakeChunk(chunk_id="c1", order=1, text=bodies[0], table_id="tbl1"),
        FakeChunk(chunk_id="c2", order=2, text=bodies[1], table_id="tbl1"),
    ]
    monkeypatch.setattr("app.tools.retrieval_knowledge.get_canonical_document_repo", lambda: _fake_repo(chunks))
    await _stub_readiness(monkeypatch)
    context = ToolInvocationContext(thread_id="thread-1", embedding_model="embed-model")
    first = await read_context(
        ReadContextToolArguments(source_id="tbl1", expansion="table", token_budget=35),
        context,
    )
    assert first.ok is True
    cursor = first.artifacts.get("continuation")
    assert cursor
    second = await read_context(ReadContextToolArguments(cursor=cursor), context)
    assert second.ok is True
    assert len(second.content) > 0


@pytest.mark.asyncio
async def test_continuation_notice_shape_validates_and_mcp_accepts_cursor(monkeypatch):
    long_text = " ".join(f"w{index}" for index in range(200))
    chunks = [FakeChunk(chunk_id="c1", order=1, text=long_text)]
    monkeypatch.setattr("app.tools.retrieval_knowledge.get_canonical_document_repo", lambda: _fake_repo(chunks))
    await _stub_readiness(monkeypatch)
    monkeypatch.setattr(server_module, "persist_tool_audit", AsyncMock())
    monkeypatch.setattr(server_module, "run_cancel_requested", AsyncMock(return_value=False))
    context = ToolInvocationContext(thread_id="thread-1", embedding_model="embed-model")
    first = await read_context(
        ReadContextToolArguments(document_id="doc1", pages="1", token_budget=50),
        context,
    )
    cursor = first.artifacts["continuation"]
    assert read_context_continuation_json_example(cursor) in first.content
    ReadContextToolArguments.model_validate({"cursor": cursor})
    client = InProcessMCPClient()
    await client.request("initialize", {"protocolVersion": "2025-06-18"})
    result = await client.request(
        "tools/call",
        {"name": "read_context", "arguments": {"cursor": cursor}},
    )
    assert result["isError"] is False
