import pytest

from runtime_protocol.tool_contract import normalize_tool_result

from app.tools.context import ToolInvocationContext
from app.tools.contracts import ReadPagesRequest
from app.tools.read_pages import read_pages


class FakeChunk:
    def __init__(self, *, chunk_id: str, order: int, page: int, text: str):
        self.chunk_id = chunk_id
        self.chunk_order = order
        self.page_start = page
        self.page_end = page
        self.body_text = text
        self.manifest_id = "manifest-1"
        self.file_hash = "doc1"
        self.source_id = f"src_{page}"
        self.section_id = None
        self.table_id = None
        self.metadata_json = {}
        self.sentence_ids = []


@pytest.mark.asyncio
async def test_read_pages_returns_page_headers_and_coverage(monkeypatch):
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

    monkeypatch.setattr("app.tools.read_pages._scoped_files", fake_scoped_files)
    monkeypatch.setattr("app.tools.read_pages.evaluate_retrieval_readiness", fake_readiness)
    monkeypatch.setattr("app.tools.read_pages.get_canonical_document_repo", lambda: FakeRepo())
    async def fake_parsed_sentences(*_args, **_kwargs):
        return None

    monkeypatch.setattr("app.tools.read_pages.get_file_parsed_sentences", fake_parsed_sentences)

    context = ToolInvocationContext(thread_id="thread-1", embedding_model="embed-model")
    result = await read_pages(
        ReadPagesRequest(document_id="doc1", page_start=8, page_end=9, char_budget=5000),
        context,
    )
    payload = normalize_tool_result(result.to_json(), tool_name="read_pages")
    assert payload["ok"] is True
    assert "--- Page 8" in payload["content"]
    assert "--- Page 9" in payload["content"]
    coverage = payload["artifacts"]["page_coverage"]
    assert coverage["pages_with_text"] == [8, 9]
    assert coverage["pages_missing"] == []