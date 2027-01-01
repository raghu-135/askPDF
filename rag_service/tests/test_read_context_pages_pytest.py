from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.agent.tool_contract import normalize_tool_result
from app.services.document_pipeline import TokenCounter
from app.tools.context import ToolInvocationContext
from app.tools.contracts import ReadContextRequest
from app.tools.retrieval_knowledge import read_context


class FakeChunk:
    def __init__(self, *, chunk_id: str, order: int, page: int, text: str, file_hash: str = "doc1"):
        self.chunk_id = chunk_id
        self.chunk_order = order
        self.page_start = page
        self.page_end = page
        self.body_text = text
        self.manifest_id = "manifest-1"
        self.file_hash = file_hash
        self.source_id = f"src_{page}"
        self.section_id = None
        self.table_id = None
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


@pytest.mark.parametrize(
    "payload,message",
    [
        ({"source_id": "src_1", "pages": "8-10", "document_id": "doc1"}, "exactly one"),
        ({}, "exactly one"),
        ({"pages": "8-9"}, "document_id is required"),
    ],
)
def test_read_context_request_rejects_invalid_page_source_combinations(payload, message):
    with pytest.raises(ValidationError) as exc:
        ReadContextRequest(**payload)
    assert message in str(exc.value).lower()


@pytest.mark.asyncio
async def test_read_context_page_mode_returns_ordered_text_and_coverage(monkeypatch):
    chunks = [
        FakeChunk(chunk_id="c1", order=1, page=8, text="Paragraph one on eight."),
        FakeChunk(chunk_id="c2", order=2, page=9, text="Paragraph on nine."),
    ]

    class FakeManifest:
        manifest_id = "manifest-1"
        source_version = "v1"
        chunking_fingerprint = "cfp"

    class FakeCanonical:
        status = "completed"
        generation = "gen1"
        extraction_fingerprint = "ext"

    async def fake_scoped_files(context, *, requested=None, services=None, **kwargs):
        return {"doc1": {"file_name": "paper.pdf"}}, {"doc1"}

    async def fake_readiness(*_args, **_kwargs):
        return {"ready": True, "manifest": FakeManifest()}

    class FakeRepo:
        async def get(self, file_hash):
            return FakeCanonical()

        async def get_chunks(self, *args, **kwargs):
            return chunks

    monkeypatch.setattr("app.tools.retrieval_knowledge._scoped_files", fake_scoped_files)
    monkeypatch.setattr(
        "app.services.document_projection_service.evaluate_retrieval_readiness",
        fake_readiness,
    )
    monkeypatch.setattr("app.tools.retrieval_knowledge.get_canonical_document_repo", lambda: FakeRepo())
    monkeypatch.setattr("app.tools.retrieval_knowledge.resolve_embedding_tokenizer", lambda _m: _tokenizer_stub())

    async def fake_parsed_sentences(*_args, **_kwargs):
        return None

    monkeypatch.setattr("app.db.get_file_parsed_sentences", fake_parsed_sentences)

    context = ToolInvocationContext(thread_id="thread-1", embedding_model="embed-model")
    result = await read_context(
        ReadContextRequest(document_id="doc1", pages="8-9", token_budget=8000),
        context,
    )
    payload = normalize_tool_result(result.to_json(), tool_name="read_context")
    assert payload["ok"] is True
    assert "--- Page 8" in payload["content"]
    assert "--- Page 9" in payload["content"]
    coverage = payload["artifacts"]["page_coverage"]
    assert coverage["pages_with_text"] == [8, 9]
    assert coverage["pages_missing"] == []
    assert payload["artifacts"]["read_mode"] == "pages"


@pytest.mark.asyncio
async def test_read_context_page_mode_reports_missing_pages(monkeypatch):
    chunks = [FakeChunk(chunk_id="c1", order=1, page=8, text="Only page eight.")]

    class FakeManifest:
        manifest_id = "manifest-1"
        source_version = "v1"
        chunking_fingerprint = "cfp"

    class FakeCanonical:
        status = "completed"
        generation = "gen1"
        extraction_fingerprint = "ext"

    async def fake_scoped_files(context, *, requested=None, services=None, **kwargs):
        return {"doc1": {"file_name": "paper.pdf"}}, {"doc1"}

    async def fake_readiness(*_args, **_kwargs):
        return {"ready": True, "manifest": FakeManifest()}

    class FakeRepo:
        async def get(self, _file_hash):
            return FakeCanonical()

        async def get_chunks(self, *args, **kwargs):
            return chunks

    monkeypatch.setattr("app.tools.retrieval_knowledge._scoped_files", fake_scoped_files)
    monkeypatch.setattr(
        "app.services.document_projection_service.evaluate_retrieval_readiness",
        fake_readiness,
    )
    monkeypatch.setattr("app.tools.retrieval_knowledge.get_canonical_document_repo", lambda: FakeRepo())
    monkeypatch.setattr("app.tools.retrieval_knowledge.resolve_embedding_tokenizer", lambda _m: _tokenizer_stub())
    monkeypatch.setattr("app.db.get_file_parsed_sentences", AsyncMock(return_value=None))

    context = ToolInvocationContext(thread_id="thread-1", embedding_model="embed-model")
    result = await read_context(
        ReadContextRequest(document_id="doc1", pages=[8, 9, 10], token_budget=8000),
        context,
    )
    payload = normalize_tool_result(result.to_json(), tool_name="read_context")
    assert payload["ok"] is True
    coverage = payload["artifacts"]["page_coverage"]
    assert coverage["pages_missing"] == [9, 10]
    assert any("page_read_gap" in line for line in payload["artifacts"].get("coverage_gaps", []))


@pytest.mark.asyncio
async def test_read_context_page_mode_continuation_cursor(monkeypatch):
    long_text = " ".join(f"w{index}" for index in range(200))
    chunks = [FakeChunk(chunk_id="c1", order=1, page=1, text=long_text)]

    class FakeManifest:
        manifest_id = "manifest-1"
        source_version = "v1"
        chunking_fingerprint = "cfp"

    class FakeCanonical:
        status = "completed"
        generation = "gen1"
        extraction_fingerprint = "ext"

    async def fake_scoped_files(context, *, requested=None, services=None, **kwargs):
        return {"doc1": {"file_name": "paper.pdf"}}, {"doc1"}

    async def fake_readiness(*_args, **_kwargs):
        return {"ready": True, "manifest": FakeManifest()}

    class FakeRepo:
        async def get(self, _file_hash):
            return FakeCanonical()

        async def get_chunks(self, *args, **kwargs):
            return chunks

    monkeypatch.setattr("app.tools.retrieval_knowledge._scoped_files", fake_scoped_files)
    monkeypatch.setattr(
        "app.services.document_projection_service.evaluate_retrieval_readiness",
        fake_readiness,
    )
    monkeypatch.setattr("app.tools.retrieval_knowledge.get_canonical_document_repo", lambda: FakeRepo())
    monkeypatch.setattr("app.tools.retrieval_knowledge.resolve_embedding_tokenizer", lambda _m: _tokenizer_stub())
    monkeypatch.setattr("app.db.get_file_parsed_sentences", AsyncMock(return_value=None))

    context = ToolInvocationContext(thread_id="thread-1", embedding_model="embed-model")
    first = await read_context(
        ReadContextRequest(document_id="doc1", pages="1", token_budget=50),
        context,
    )
    first_payload = normalize_tool_result(first.to_json(), tool_name="read_context")
    from runtime_protocol.tool_contract import validate_tool_result_payload

    validate_tool_result_payload(first_payload)
    assert first_payload["artifacts"]["truncated"] is True
    cursor = first_payload["artifacts"]["continuation"]
    assert cursor

    second = await read_context(
        ReadContextRequest(document_id="doc1", pages="1", token_budget=50, cursor=cursor),
        context,
    )
    second_payload = normalize_tool_result(second.to_json(), tool_name="read_context")
    assert second_payload["ok"] is True
    assert len(second_payload["content"]) > 0


@pytest.mark.asyncio
async def test_read_context_pages_mode_transport_preview_handles_long_continuation_cursor(monkeypatch):
    """Wide page ranges with realistic manifest ids must produce cursors within the shared limit."""
    from runtime_protocol.read_context_cursor import READ_CONTEXT_CURSOR_MAX_LENGTH
    from runtime_protocol.read_context_pages import MAX_READ_CONTEXT_PAGES_SPAN

    long_text = " ".join(f"w{index}" for index in range(120))
    chunks = [
        FakeChunk(chunk_id=f"c{page}", order=page, page=page, text=long_text, file_hash="doc1")
        for page in range(1, MAX_READ_CONTEXT_PAGES_SPAN + 1)
    ]

    class FakeManifest:
        manifest_id = "12345678-1234-5678-9012-123456789abc"
        source_version = "s" * 64
        chunking_fingerprint = "cfp"

    class FakeCanonical:
        status = "completed"
        generation = "g" * 32
        extraction_fingerprint = "ext"

    async def fake_scoped_files(context, *, requested=None, services=None, **kwargs):
        return {"doc1": {"file_name": "paper.pdf"}}, {"doc1"}

    async def fake_readiness(*_args, **_kwargs):
        return {"ready": True, "manifest": FakeManifest()}

    class FakeRepo:
        async def get(self, _file_hash):
            return FakeCanonical()

        async def get_chunks(self, *args, **kwargs):
            return chunks

    monkeypatch.setattr("app.tools.retrieval_knowledge._scoped_files", fake_scoped_files)
    monkeypatch.setattr(
        "app.services.document_projection_service.evaluate_retrieval_readiness",
        fake_readiness,
    )
    monkeypatch.setattr("app.tools.retrieval_knowledge.get_canonical_document_repo", lambda: FakeRepo())
    monkeypatch.setattr("app.tools.retrieval_knowledge.resolve_embedding_tokenizer", lambda _m: _tokenizer_stub())
    monkeypatch.setattr("app.db.get_file_parsed_sentences", AsyncMock(return_value=None))

    requested = ",".join(str(page) for page in range(1, 51))
    context = ToolInvocationContext(
        thread_id="thread-transport-preview",
        run_id="run-transport-preview",
        embedding_model="embed-model",
        tool_call_id="tool-call-preview",
        mcp_request_id="mcp-req-preview",
    )
    result = await read_context(
        ReadContextRequest(document_id="doc1", pages=requested, token_budget=80),
        context,
    )
    payload = normalize_tool_result(result.to_json(), tool_name="read_context")
    from runtime_protocol.tool_contract import validate_tool_result_payload

    validate_tool_result_payload(payload)
    cursor = payload["artifacts"].get("continuation")
    assert cursor
    assert len(cursor) <= READ_CONTEXT_CURSOR_MAX_LENGTH
    ReadContextRequest(
        document_id="doc1",
        pages=requested,
        token_budget=80,
        cursor=cursor,
    )
    assert cursor in payload["content"]
    assert payload["artifacts"].get("truncated") is True
