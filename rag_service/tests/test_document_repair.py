from types import SimpleNamespace
from unittest.mock import AsyncMock
import hashlib

import pytest

from app.services import document_projection_service
from app.services import embedding_materialization_service
from app.services.document_pipeline import CANONICAL_SCHEMA_VERSION, EXTRACTION_PIPELINE_VERSION
from app.tools.context import ToolInvocationContext
from app.tools.contracts import SearchKnowledgeRequest
from app.tools import retrieval_knowledge


@pytest.fixture(autouse=True)
def _test_sentence_pipeline_identity(monkeypatch):
    identity = lambda: "en_core_web_sm:test-double"
    monkeypatch.setattr(document_projection_service, "sentence_pipeline_identity", identity)
    from app.services import document_conversion_service

    monkeypatch.setattr(document_conversion_service, "sentence_pipeline_identity", identity)


@pytest.mark.asyncio
async def test_readiness_does_not_consider_an_unrelated_published_manifest(monkeypatch):
    canonical = SimpleNamespace(
        file_hash="file-a",
        generation="current-generation",
        extraction_fingerprint="extract-a",
        docling_version="unknown",
        status="completed",
        source_metadata_json={
            "_file_hash": "file-a",
            "_extraction_contract_fingerprint": document_projection_service._current_extraction_contract_fingerprint(),
            "_extraction_pipeline_version": EXTRACTION_PIPELINE_VERSION,
        },
        document_json={
            "schema_version": CANONICAL_SCHEMA_VERSION,
            "docling": {},
            "elements": [],
            "sections": [],
        },
    )
    config = SimpleNamespace(fingerprint="tokenizer-a", identity="tokenizer-a", revision=None, effective_input_limit=512)
    manifest = SimpleNamespace(
        status="completed",
        vector_status="completed",
        published_at=object(),
        superseded_at=None,
        generation="current-generation",
        expected_chunk_count=1,
        expected_source_ids=["current-source"],
        vector_count=0,
        manifest_id="current-manifest",
        chunking_fingerprint=document_projection_service.retrieval_chunking_fingerprint(canonical, "model-a", config.fingerprint),
        extraction_fingerprint=canonical.extraction_fingerprint,
        source_version=document_projection_service.retrieval_source_version(
            canonical.file_hash, canonical, "model-a",
            document_projection_service.retrieval_chunking_fingerprint(canonical, "model-a", config.fingerprint),
        ),
        is_current=False,
    )

    class Repo:
        async def get(self, _file_hash):
            return canonical

        async def get_manifest(self, *_args, **_kwargs):
            return manifest

        async def get_chunks(self, *_args, **_kwargs):
            return []

    class VectorDb:
        async def has_file_indexed_chunks(self, *_args, **_kwargs):
            return False

    monkeypatch.setattr(document_projection_service, "get_canonical_document_repo", lambda: Repo())
    monkeypatch.setattr(document_projection_service, "resolve_embedding_tokenizer", lambda _model: (config, None))
    monkeypatch.setattr("app.db.vector.get_vector_db", lambda: VectorDb())

    readiness = await document_projection_service.evaluate_retrieval_readiness("file-a", "model-a")

    assert readiness["ready"] is False
    assert "fallback_ready" not in readiness
    assert readiness["reason"] == "manifest_incomplete"


@pytest.mark.asyncio
async def test_missing_tokenizer_fails_before_repair_scheduling(monkeypatch):
    from app.services.embedding_tokenizer import EmbeddingTokenizerUnavailableError

    def fail_tokenizer(_model):
        raise EmbeddingTokenizerUnavailableError("configure tokenizer")

    async def fail_if_called(**_kwargs):
        raise AssertionError("tokenizer failure must not schedule an embedding job")

    monkeypatch.setattr(
        document_projection_service,
        "resolve_embedding_tokenizer",
        fail_tokenizer,
    )
    monkeypatch.setattr(
        "app.services.embedding_materialization_service.ensure_embedding_job",
        fail_if_called,
    )

    with pytest.raises(EmbeddingTokenizerUnavailableError, match="configure tokenizer"):
        await document_projection_service.evaluate_retrieval_readiness(
            "file-a", "model-a", thread_id="thread-a"
        )


def test_retrieval_source_version_changes_with_manifest_inputs():
    canonical = SimpleNamespace(
        generation="generation-a",
        extraction_fingerprint="extraction-a",
    )
    first = document_projection_service.retrieval_source_version(
        "file-a", canonical, "model-a", "chunking-a"
    )
    assert first == document_projection_service.retrieval_source_version(
        "file-a", canonical, "model-a", "chunking-a"
    )
    assert first != document_projection_service.retrieval_source_version(
        "file-a", canonical, "model-a", "chunking-b"
    )


@pytest.mark.asyncio
async def test_readiness_uses_persisted_manifest_without_materializing(monkeypatch):
    canonical = SimpleNamespace(
        file_hash="file-a",
        generation="current-generation",
        extraction_fingerprint="extract-a",
        docling_version="unknown",
        status="completed",
        source_metadata_json={
            "_file_hash": "file-a",
            "_extraction_contract_fingerprint": document_projection_service._current_extraction_contract_fingerprint(),
            "_extraction_pipeline_version": EXTRACTION_PIPELINE_VERSION,
        },
        document_json={"schema_version": CANONICAL_SCHEMA_VERSION, "docling": {}, "elements": [], "sections": []},
    )
    config = SimpleNamespace(fingerprint="tokenizer-a", identity="tokenizer-a", revision=None, effective_input_limit=512)
    expected = ["source-a"]
    manifest = SimpleNamespace(
        status="completed",
        vector_status="completed",
        published_at=object(),
        superseded_at=None,
        generation=canonical.generation,
        expected_chunk_count=1,
        expected_chunk_ids=["chunk-a"],
        expected_source_ids=expected,
        vector_count=1,
        manifest_id="manifest-a",
        embedding_model="model-a",
        chunking_fingerprint=document_projection_service.retrieval_chunking_fingerprint(canonical, "model-a", config.fingerprint),
        file_hash="file-a",
        extraction_fingerprint=canonical.extraction_fingerprint,
        source_version=document_projection_service.retrieval_source_version(
            canonical.file_hash, canonical, "model-a",
            document_projection_service.retrieval_chunking_fingerprint(canonical, "model-a", config.fingerprint),
        ),
        is_current=True,
    )

    class Repo:
        async def get(self, _file_hash):
            return canonical

        async def get_manifest(self, *_args, **_kwargs):
            return manifest

        async def get_chunks(self, *_args, **_kwargs):
            return [SimpleNamespace(
                chunk_id="chunk-a",
                source_id="source-a",
                manifest_id="manifest-a",
                file_hash="file-a",
                embedding_model="model-a",
                generation=canonical.generation,
            )]

    class VectorDb:
        async def has_file_indexed_chunks(self, *_args, **_kwargs):
            return True

    async def fail_materialization(**_kwargs):
        raise AssertionError("readiness must not materialize a projection")

    monkeypatch.setattr(document_projection_service, "get_canonical_document_repo", lambda: Repo())
    monkeypatch.setattr(document_projection_service, "resolve_embedding_tokenizer", lambda _model: (config, None))
    monkeypatch.setattr(document_projection_service, "ensure_retrieval_projection", fail_materialization)
    monkeypatch.setattr("app.db.vector.get_vector_db", lambda: VectorDb())

    readiness = await document_projection_service.evaluate_retrieval_readiness("file-a", "model-a")

    assert readiness["ready"] is True
    assert readiness["manifest"].manifest_id == "manifest-a"


@pytest.mark.asyncio
async def test_stale_reading_cache_is_rejected_before_serving(monkeypatch):
    canonical = SimpleNamespace(
        file_hash="file-a",
        generation="generation-current",
        extraction_fingerprint="extract-current",
        docling_version="unknown",
        status="completed",
        source_metadata_json={
            "_file_hash": "file-a",
            "_extraction_contract_fingerprint": document_projection_service._current_extraction_contract_fingerprint(),
            "_extraction_pipeline_version": EXTRACTION_PIPELINE_VERSION,
        },
        document_json={"schema_version": CANONICAL_SCHEMA_VERSION, "docling": {}, "elements": [], "sections": []},
    )
    monkeypatch.setattr(document_projection_service, "get_canonical_document_repo", lambda: SimpleNamespace(get=lambda _hash: _get_value(canonical)))
    monkeypatch.setattr(
        document_projection_service,
        "get_file_parsed_sentences",
        lambda _hash: _get_value({"version": "2.0", "generation": "generation-old", "extraction_fingerprint": "extract-old", "sentences": []}),
    )

    freshness = await document_projection_service.evaluate_document_freshness("file-a", require_reading=True)

    assert freshness["canonical_ready"] is True
    assert freshness["reading_ready"] is False
    assert freshness["reason"] == "reading_stale"


async def _get_value(value):
    return value


def test_manifest_validation_rejects_equal_count_rows_from_another_manifest():
    manifest = SimpleNamespace(
        manifest_id="new-manifest",
        file_hash="file-a",
        generation="generation-a",
        extraction_fingerprint="extraction-a",
        chunking_fingerprint="chunking-a",
        source_version="source-a",
        expected_chunk_count=2,
        expected_chunk_ids=["new-1", "new-2"],
        expected_source_ids=["src-new-1", "src-new-2"],
    )
    rows = [
        SimpleNamespace(chunk_id="old-1", source_id="src-old-1", manifest_id="old-manifest", file_hash="file-a", embedding_model="model-a"),
        SimpleNamespace(chunk_id="old-2", source_id="src-old-2", manifest_id="old-manifest", file_hash="file-a", embedding_model="model-a"),
    ]
    canonical = SimpleNamespace(file_hash="file-a", generation="generation-a", extraction_fingerprint="extraction-a")
    assert document_projection_service._manifest_rows_complete(manifest, rows, canonical, "model-a") is False


def test_canonical_schema_version_invalidates_extraction_fingerprint(monkeypatch):
    try:
        from app.services import document_conversion_service
    except ImportError as exc:
        pytest.skip(f"Docling runtime is unavailable in this host environment: {exc}")
    original = document_conversion_service.current_extraction_fingerprint(b"fixture-pdf")
    monkeypatch.setattr(document_conversion_service, "CANONICAL_SCHEMA_VERSION", "docling-canonical-v-next")
    changed = document_conversion_service.current_extraction_fingerprint(b"fixture-pdf")
    assert changed != original


def test_current_extraction_fingerprint_uses_document_extraction_contract():
    from app.services import document_conversion_service
    from app.services.document_extraction_contract import extraction_configuration

    config = extraction_configuration(sentence_model="en_core_web_sm:test-double")
    assert config["generate_parsed_pages"] is True
    fingerprint = document_conversion_service.current_extraction_fingerprint(b"upload-bytes")
    contract_fingerprint = document_conversion_service.current_extraction_contract_fingerprint()
    assert fingerprint
    assert contract_fingerprint
    assert fingerprint != contract_fingerprint


@pytest.mark.asyncio
async def test_enqueue_pdf_conversion_computes_extraction_fingerprint(monkeypatch):
    from app.services import document_conversion_service

    captured: dict = {}

    class Repo:
        async def get(self, _file_hash):
            return None

        async def ensure_conversion_job(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace()

    monkeypatch.setattr(document_conversion_service, "get_canonical_document_repo", lambda: Repo())
    await document_conversion_service.enqueue_pdf_conversion(
        file_hash="file-hash",
        data=b"pdf-bytes",
        file_name="doc.pdf",
    )
    assert captured.get("extraction_fingerprint")
    assert captured.get("generation")


def test_page_normalization_expands_compact_ranges():
    assert retrieval_knowledge._normalise_pages("12-14") == [12, 13, 14]
    assert retrieval_knowledge._normalise_pages(["2", "4-5"]) == [2, 4, 5]


@pytest.mark.asyncio
async def test_search_enqueues_repair_and_reports_indexing_in_progress(monkeypatch):
    queued = []

    async def readiness(_file_hash, _model, **_kwargs):
        return {"ready": False, "canonical_ready": True, "reason": "manifest_incomplete", "source_version": "repair-a", "repair_source_version": "repair-a"}

    async def enqueue(**kwargs):
        queued.append(kwargs)

    class Services:
        async def document_lookup(self, _thread_id):
            return {"file-a": {}}

    monkeypatch.setattr(document_projection_service, "evaluate_retrieval_readiness", readiness)
    monkeypatch.setattr("app.services.embedding_materialization_service.ensure_embedding_job", enqueue)

    result = await retrieval_knowledge.search_knowledge(
        SearchKnowledgeRequest(query="what is this?"),
        ToolInvocationContext(thread_id="thread-a", embedding_model="model-a"),
        services=Services(),
    )

    assert result.ok is True
    assert "indexing_in_progress" in result.warnings
    assert result.artifacts["repair_scheduled"] is True
    assert queued == [{
        "resource_type": "document",
        "resource_id": "file-a",
        "scope_id": "thread-a",
        "embedding_model": "model-a",
        "source_version": "repair-a",
        "requeue_completed": True,
    }]


@pytest.mark.asyncio
async def test_document_embedding_waits_for_conversion_without_charging_retry(monkeypatch):
    job = SimpleNamespace(
        id="job-1",
        resource_type="document",
        resource_id="file-a",
        scope_id="thread-a",
        embedding_model="model-a",
        source_version="conversion-version",
    )
    pending = document_projection_service.DocumentConversionPendingError("file-a")
    freshness = {"canonical_ready": False, "source_version": None}
    monkeypatch.setattr(document_projection_service, "evaluate_document_freshness", AsyncMock(return_value=freshness))
    monkeypatch.setattr(document_projection_service, "ensure_retrieval_projection", AsyncMock(side_effect=pending))
    deferred = AsyncMock()
    monkeypatch.setattr(embedding_materialization_service, "defer_embedding_job", deferred)
    await embedding_materialization_service.process_embedding_job(job)
    deferred.assert_awaited_once_with(job, reason="waiting for canonical document conversion")


@pytest.mark.asyncio
async def test_document_embedding_refreshes_stale_thread_version_without_indexing(monkeypatch):
    job = SimpleNamespace(
        id="job-1",
        resource_type="document",
        resource_id="file-a",
        scope_id="thread-a",
        embedding_model="model-a",
        source_version="old-version",
    )
    monkeypatch.setattr(
        document_projection_service,
        "evaluate_document_freshness",
        AsyncMock(return_value={"canonical_ready": True, "source_version": "new-version"}),
    )
    deferred = AsyncMock()
    monkeypatch.setattr(embedding_materialization_service, "defer_embedding_job", deferred)
    await embedding_materialization_service.process_embedding_job(job)
    deferred.assert_awaited_once_with(
        job,
        source_version="new-version",
        reason="document retrieval target refreshed",
    )


@pytest.mark.asyncio
async def test_ready_empty_search_reports_no_relevant_content(monkeypatch):
    captured = {}
    class Services:
        async def document_lookup(self, _thread_id):
            return {"file-a": {}}

        async def embed(self, _model, _query):
            return [0.1]

        async def rerank(self, _query, raw):
            return raw

        def vector_db(self):
            class VectorDb:
                async def search_knowledge_sources(self, **_kwargs):
                    captured.update(_kwargs)
                    return []
            return VectorDb()

    manifest = SimpleNamespace(file_hash="file-a", generation="generation-a", manifest_id="manifest-a")
    async def readiness(_file_hash, _model, **_kwargs):
        return {"ready": True, "canonical_ready": True, "manifest": manifest, "metadata": {}, "source_version": "ready-a", "repair_source_version": "ready-a"}

    monkeypatch.setattr(document_projection_service, "evaluate_retrieval_readiness", readiness)
    result = await retrieval_knowledge.search_knowledge(
        SearchKnowledgeRequest(query="Which section refers to page 10?"),
        ToolInvocationContext(thread_id="thread-a", embedding_model="model-a"),
        services=Services(),
    )

    assert result.ok is True
    assert result.warnings == ["no_relevant_content"]
    assert "indexing_in_progress" not in result.warnings
    assert result.artifacts["readiness"] == "ready"
    assert captured["pages"] == []


@pytest.mark.asyncio
async def test_document_discovery_uses_file_identity_and_title(monkeypatch):
    class CanonicalRepo:
        async def get(self, _file_hash):
            return SimpleNamespace(
                source_metadata_json={"original_title": "Canonical title.pdf"},
                document_json={"filename": "fallback.pdf"},
            )

    class File:
        file_name = "Displayed title.pdf"

    class Services:
        async def document_lookup(self, _thread_id):
            return {"file-a": {}}

        async def embed(self, _model, _query):
            return [0.1]

        async def rerank(self, _query, raw):
            return raw

        def vector_db(self):
            class VectorDb:
                async def search_knowledge_sources(self, **_kwargs):
                    return [{
                        "file_hash": "file-a",
                        "score": 0.9,
                        "text": "context",
                        "metadata": {
                            "section_id": "section-a",
                            "pages": "12-14",
                            "source_element_ids": ["element-a"],
                            "generation": "g",
                            "manifest_id": "m",
                            "extraction_fingerprint": "x",
                        },
                    }]
            return VectorDb()

    monkeypatch.setattr(retrieval_knowledge, "get_canonical_document_repo", lambda: CanonicalRepo())
    monkeypatch.setattr("app.db.get_file", lambda _file_hash: _get_file(File()))
    async def readiness(_file_hash, _model, **_kwargs):
        return {"ready": True, "canonical_ready": True, "manifest": SimpleNamespace(file_hash="file-a", generation="g", manifest_id="m"), "metadata": {}, "source_version": "ready-a"}
    monkeypatch.setattr(document_projection_service, "evaluate_retrieval_readiness", readiness)

    result = await retrieval_knowledge.search_knowledge(
        SearchKnowledgeRequest(query="context", level="document"),
        ToolInvocationContext(thread_id="thread-a", embedding_model="model-a"),
        services=Services(),
    )

    assert result.sources[0]["source_id"] == "file-a"
    assert result.sources[0]["title"] == "Displayed title.pdf"
    assert result.sources[0]["pages"] == [12, 13, 14]


@pytest.mark.asyncio
async def test_reconcile_enqueues_missing_thread_version_pointer(monkeypatch):
    captured = {}
    queued = []

    async def readiness(_file_hash, _model, **kwargs):
        captured["thread_id"] = kwargs.get("thread_id")
        if kwargs.get("thread_id"):
            return {
                "ready": False,
                "canonical_ready": True,
                "source_version": "version-a",
                "reason": "thread_version_missing",
            }
        return {"ready": True, "canonical_ready": True, "source_version": "version-a"}

    async def enqueue(**kwargs):
        queued.append(kwargs)

    monkeypatch.setattr(embedding_materialization_service, "require_embedding_model_ready", AsyncMock())
    monkeypatch.setattr(
        "app.db.get_effective_thread_files",
        AsyncMock(return_value=[SimpleNamespace(file_hash="file-a", file_name="paper.pdf")]),
    )
    monkeypatch.setattr(document_projection_service, "evaluate_retrieval_readiness", readiness)
    monkeypatch.setattr(embedding_materialization_service, "ensure_embedding_job", enqueue)
    monkeypatch.setattr(
        embedding_materialization_service,
        "get_vector_db",
        lambda: SimpleNamespace(has_chat_memory_indexed=AsyncMock(return_value=True)),
    )
    monkeypatch.setattr("app.db.get_thread_turns", AsyncMock(return_value=[]))
    monkeypatch.setattr(embedding_materialization_service, "async_session_maker", _empty_sessionmaker())

    counts = await embedding_materialization_service.reconcile_thread_embedding_targets("thread-a", "model-a")

    assert captured["thread_id"] == "thread-a"
    assert queued == [{
        "resource_type": "document",
        "resource_id": "file-a",
        "scope_id": "thread-a",
        "embedding_model": "model-a",
        "source_version": "version-a",
        "requeue_completed": True,
    }]
    assert counts["documents"] == 1


@pytest.mark.asyncio
async def test_reconcile_enqueues_chat_memory_without_compact_text(monkeypatch):
    queued = []
    turn = SimpleNamespace(
        id="turn-a",
        payload={"question": "What is PCA?", "answer": "A projection.", "metadata": {}},
    )

    async def enqueue(**kwargs):
        queued.append(kwargs)

    monkeypatch.setattr(embedding_materialization_service, "require_embedding_model_ready", AsyncMock())
    monkeypatch.setattr("app.db.get_effective_thread_files", AsyncMock(return_value=[]))
    monkeypatch.setattr(embedding_materialization_service, "ensure_embedding_job", enqueue)
    monkeypatch.setattr(
        embedding_materialization_service,
        "get_vector_db",
        lambda: SimpleNamespace(has_chat_memory_indexed=AsyncMock(return_value=False)),
    )
    monkeypatch.setattr("app.db.get_thread_turns", AsyncMock(return_value=[turn]))
    monkeypatch.setattr(embedding_materialization_service, "async_session_maker", _empty_sessionmaker())

    counts = await embedding_materialization_service.reconcile_thread_embedding_targets("thread-a", "model-a")

    compact = "Q: What is PCA?\nA: A projection."
    expected_version = hashlib.sha256(f"{compact}\nA projection.".encode()).hexdigest()
    assert counts["chat_memories"] == 1
    assert queued == [{
        "resource_type": "chat_memory",
        "resource_id": "turn-a",
        "scope_id": "thread-a",
        "embedding_model": "model-a",
        "source_version": expected_version,
        "requeue_completed": False,
    }]


def test_chat_memory_source_version_matches_compact_hash():
    version = embedding_materialization_service.chat_memory_source_version("What is PCA?", "A projection.")
    compact = embedding_materialization_service.chat_memory_source_text("What is PCA?", "A projection.")
    assert version == hashlib.sha256(f"{compact}\nA projection.".encode()).hexdigest()


def test_document_enqueue_callers_share_helper():
    import inspect

    from app.api import files as files_api
    from app.api import threads as threads_api
    from app.services import file_processing_service
    from app.tools import retrieval_knowledge

    assert "enqueue_document_embedding_if_needed" in inspect.getsource(
        file_processing_service._enqueue_document_embedding_job
    )
    assert "enqueue_document_embedding_if_needed" in inspect.getsource(
        retrieval_knowledge._schedule_document_repair
    )
    assert "enqueue_document_embedding_if_needed" in inspect.getsource(
        embedding_materialization_service.list_unready_document_targets
    )
    assert "enqueue_document_embedding_if_needed" in inspect.getsource(files_api)
    assert "enqueue_document_embedding_if_needed" in inspect.getsource(threads_api)


def test_live_chat_indexers_share_persisted_turn_helper():
    import inspect

    from app.services import agent_runtime_projection
    from app.services import agent_task_chat_publish

    assert "index_persisted_chat_turn" in inspect.getsource(agent_runtime_projection)
    assert "index_persisted_chat_turn" in inspect.getsource(agent_task_chat_publish)


@pytest.mark.asyncio
async def test_process_rejects_unknown_resource_type():
    job = SimpleNamespace(resource_type="web_search", id="job-1")
    with pytest.raises(RuntimeError, match="Unsupported embedding job resource type"):
        await embedding_materialization_service.process_embedding_job(job)


@pytest.mark.asyncio
async def test_chat_memory_job_defers_when_source_version_changes(monkeypatch):
    job = SimpleNamespace(
        id="job-1",
        resource_type="chat_memory",
        resource_id="turn-a",
        scope_id="thread-a",
        embedding_model="model-a",
        source_version="stale-version",
    )
    turn = SimpleNamespace(
        id="turn-a",
        thread_id="thread-a",
        payload={"question": "What is PCA?", "answer": "A projection.", "metadata": {}},
        completed_at=None,
        created_at=None,
    )
    deferred = AsyncMock()

    class Session:
        async def get(self, _model, resource_id):
            assert resource_id == "turn-a"
            return turn

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

    monkeypatch.setattr(embedding_materialization_service, "async_session_maker", lambda: Session())
    monkeypatch.setattr(embedding_materialization_service, "defer_embedding_job", deferred)

    await embedding_materialization_service.process_embedding_job(job)

    current = embedding_materialization_service.chat_memory_source_version("What is PCA?", "A projection.")
    deferred.assert_awaited_once_with(job, source_version=current, reason="chat memory source changed")


@pytest.mark.asyncio
async def test_web_search_index_skips_existing_snippet(monkeypatch):
    from app.db.vector.adapter import web_search_snippet_hash, web_search_vector_uuid
    from app.rag import indexer

    existing_id = web_search_vector_uuid("model-a", "thread-a", web_search_snippet_hash("same snippet"))
    embedded = []
    inserted = []

    class DB:
        collection_manager = SimpleNamespace(validate_vectors_for_model=AsyncMock(return_value=True))

        async def existing_web_search_object_ids(self, _model, _ids):
            return {existing_id}

        async def index_web_search_chunks(self, **kwargs):
            inserted.append(kwargs)
            return len(kwargs["texts"])

    monkeypatch.setattr(indexer, "get_vector_db", lambda: DB())
    monkeypatch.setattr(
        indexer,
        "generate_embeddings",
        AsyncMock(side_effect=lambda texts, model: embedded.append(list(texts)) or [[0.1] for _ in texts]),
    )

    result = await indexer.index_web_search_for_thread(
        thread_id="thread-a",
        query="q",
        texts=["same snippet", "new snippet"],
        urls=["https://a.example", "https://b.example"],
        titles=["A", "B"],
        embedding_model="model-a",
    )

    assert result["status"] == "success"
    assert result["chunks_count"] == 1
    assert embedded == [["new snippet"]]
    assert inserted[0]["texts"] == ["new snippet"]
    assert inserted[0]["urls"] == ["https://b.example"]


@pytest.mark.asyncio
async def test_web_search_index_skips_embed_when_all_snippets_exist(monkeypatch):
    from app.db.vector.adapter import web_search_snippet_hash, web_search_vector_uuid
    from app.rag import indexer

    existing_id = web_search_vector_uuid("model-a", "thread-a", web_search_snippet_hash("same snippet"))
    generate = AsyncMock()
    insert = AsyncMock()

    class DB:
        collection_manager = SimpleNamespace(validate_vectors_for_model=AsyncMock(return_value=True))

        async def existing_web_search_object_ids(self, _model, _ids):
            return {existing_id}

        index_web_search_chunks = insert

    monkeypatch.setattr(indexer, "get_vector_db", lambda: DB())
    monkeypatch.setattr(indexer, "generate_embeddings", generate)

    result = await indexer.index_web_search_for_thread(
        thread_id="thread-a",
        query="q",
        texts=["same snippet"],
        urls=["https://a.example"],
        titles=["A"],
        embedding_model="model-a",
    )

    assert result == {"status": "success", "chunks_count": 0}
    generate.assert_not_awaited()
    insert.assert_not_awaited()


def test_web_search_vector_uuid_is_content_and_thread_scoped():
    from app.db.vector.adapter import web_search_snippet_hash, web_search_vector_uuid

    digest = web_search_snippet_hash("  Hello   world ")
    assert digest == web_search_snippet_hash("Hello world")
    first = web_search_vector_uuid("model-a", "thread-a", digest)
    other_thread = web_search_vector_uuid("model-a", "thread-b", digest)
    assert first != other_thread
    assert first == web_search_vector_uuid("model-a", "thread-a", digest)
    assert first != web_search_vector_uuid("model-a", "thread-a", web_search_snippet_hash("different"))


def _empty_sessionmaker():
    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        def begin(self):
            return self

        async def execute(self, *_args, **_kwargs):
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

    def maker():
        return Session()

    return maker


@pytest.mark.asyncio
async def test_background_index_enqueues_embedding_job_instead_of_indexing(monkeypatch):
    from app.services import file_processing_service

    queued = []
    indexed = []

    monkeypatch.setattr(file_processing_service, "_enqueue_pdf_conversion", AsyncMock())
    monkeypatch.setattr(file_processing_service, "update_indexing_status", AsyncMock())
    monkeypatch.setattr(
        document_projection_service,
        "evaluate_retrieval_readiness",
        AsyncMock(return_value={"ready": False, "canonical_ready": True, "source_version": "version-a"}),
    )
    monkeypatch.setattr(
        "app.services.embedding_materialization_service.ensure_embedding_job",
        AsyncMock(side_effect=lambda **kwargs: queued.append(kwargs)),
    )
    monkeypatch.setattr(
        file_processing_service,
        "index_document_for_thread",
        AsyncMock(side_effect=lambda **kwargs: indexed.append(kwargs) or {"status": "success"}),
    )

    await file_processing_service._background_index("file-a", "thread-a", "model-a", "paper.pdf", "")

    assert indexed == []
    assert queued == [{
        "resource_type": "document",
        "resource_id": "file-a",
        "scope_id": "thread-a",
        "embedding_model": "model-a",
        "source_version": "version-a",
        "requeue_completed": True,
    }]


@pytest.mark.asyncio
async def test_queue_file_processing_enqueues_browser_capture_conversion(monkeypatch):
    from app.db import FileSourceType
    from app.services import file_processing_service

    enqueued = []
    monkeypatch.setattr(file_processing_service, "create_or_get_file", AsyncMock())
    monkeypatch.setattr(file_processing_service, "add_file_to_thread", AsyncMock())
    monkeypatch.setattr(
        file_processing_service,
        "_enqueue_pdf_conversion",
        AsyncMock(side_effect=lambda file_hash, file_name: enqueued.append((file_hash, file_name))),
    )
    monkeypatch.setattr(file_processing_service, "get_file_status", AsyncMock(return_value={"parsing": {"status": "pending"}, "indexing": {"status": "pending"}}))
    monkeypatch.setattr(file_processing_service, "update_indexing_status", AsyncMock())
    monkeypatch.setattr(file_processing_service, "update_parsing_status", AsyncMock())
    monkeypatch.setattr(file_processing_service, "get_file_parsed_sentences", AsyncMock(return_value=None))
    monkeypatch.setattr(file_processing_service, "get_canonical_document_repo", lambda: SimpleNamespace(get=AsyncMock(return_value=None)))
    monkeypatch.setattr(document_projection_service, "evaluate_document_freshness", AsyncMock(return_value={"canonical_ready": False, "reading_ready": False}))
    monkeypatch.setattr("app.db.get_scoped_indexing_status", lambda *_args, **_kwargs: {"status": "pending"})

    await file_processing_service.queue_file_processing(
        background_tasks=SimpleNamespace(add_task=lambda *_args, **_kwargs: None),
        thread=SimpleNamespace(id="thread-a", embedding_model="model-a"),
        file_hash="capture-a",
        file_name="Captured page",
        source_type=FileSourceType.BROWSER.value,
    )

    assert enqueued == [("capture-a", "Captured page")]


@pytest.mark.asyncio
async def test_ready_manifest_lookup_requires_source_version():
    from app.db.repositories.canonical_document_repo import CanonicalDocumentRepository

    repo = CanonicalDocumentRepository()
    with pytest.raises(ValueError, match="nonempty source_version"):
        await repo.get_ready_manifest("file-a", "model-a", "generation-a", "chunk-a", "")


LEGACY_EXTRACTION_PIPELINE_VERSION = "docling-pdf-v15"


def _legacy_extraction_contract_fingerprint() -> str:
    from app.services.document_conversion_service import extraction_configuration
    from app.services.document_pipeline import CANONICAL_SCHEMA_VERSION, stable_fingerprint

    return stable_fingerprint(
        LEGACY_EXTRACTION_PIPELINE_VERSION,
        CANONICAL_SCHEMA_VERSION,
        extraction_configuration(sentence_model=document_projection_service.sentence_pipeline_identity()),
        True,
    )


def _sample_pdf_bytes() -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.draw_rect(fitz.Rect(40, 40, 160, 120), color=(1, 0, 0), fill=(1, 0.8, 0.8))
    data = doc.tobytes()
    doc.close()
    return data


def _picture_canonical_elements():
    from app.services.document_pipeline import build_canonical_payload, derive_hierarchy

    docling_export = {
        "pages": [{"size": {"width": 400.0, "height": 300.0}}],
        "texts": [
            {
                "self_ref": "#/texts/0",
                "label": "caption",
                "text": "Figure 1: Revenue trend",
                "prov": [],
            }
        ],
        "pictures": [
            {
                "self_ref": "#/pictures/0",
                "label": "picture",
                "captions": [{"$ref": "#/texts/0"}],
                "prov": [
                    {
                        "page_no": 1,
                        "bbox": {"l": 40, "t": 260, "r": 160, "b": 180, "coord_origin": "BOTTOMLEFT"},
                    }
                ],
            }
        ],
        "body": {"children": [{"$ref": "#/pictures/0"}]},
    }

    class FakeDocument:
        def export_to_dict(self):
            return docling_export

    payload = build_canonical_payload(FakeDocument(), filename="fig.pdf", document_identity="fig-file")
    sections, elements = derive_hierarchy(payload)
    payload["sections"] = sections
    payload["elements"] = elements
    return payload, sections, elements


@pytest.mark.asyncio
async def test_thread_reconcile_repairs_legacy_v15_canonical_for_picture_assets(
    monkeypatch,
    session,
    test_session_maker,
    sample_thread,
):
    """PR #150 picture rows require v16; v15 canonicals must reconvert on thread open."""
    from datetime import datetime

    from app.db.models_sqlmodel import CanonicalDocument, DocumentElement, File, ThreadFile
    from app.db.repositories import canonical_document_repo
    from app.db.repositories.canonical_document_repo import CanonicalDocumentRepository
    from app.services import document_conversion_service
    from app.services.document_pipeline import project_sentences, stable_identity

    monkeypatch.setattr(canonical_document_repo, "async_session_maker", test_session_maker)

    file_hash = "a" * 32
    pdf_bytes = _sample_pdf_bytes()
    legacy_contract = _legacy_extraction_contract_fingerprint()
    legacy_fingerprint = document_conversion_service.stable_fingerprint(
        hashlib.sha256(pdf_bytes).hexdigest(),
        legacy_contract,
    )
    legacy_generation = stable_identity("conversion", file_hash, legacy_fingerprint)
    stale_payload = {
        "schema_version": CANONICAL_SCHEMA_VERSION,
        "docling": {"pages": [{"size": {"width": 400.0, "height": 300.0}}], "texts": []},
        "elements": [
            {
                "element_id": "paragraph-1",
                "element_type": "paragraph",
                "label": "paragraph",
                "text": "Legacy body without persisted picture rows.",
                "pages": [1],
                "provenance": [],
            }
        ],
        "sections": [],
        "reading_projection": [],
    }
    session.add(File(file_hash=file_hash, file_name="fig.pdf"))
    await session.flush()
    session.add(
        ThreadFile(
            thread_id=sample_thread.id,
            file_hash=file_hash,
            added_at=datetime.utcnow(),
        )
    )
    await session.flush()
    session.add(
        CanonicalDocument(
            file_hash=file_hash,
            generation=legacy_generation,
            extraction_fingerprint=legacy_fingerprint,
            status="completed",
            document_json=stale_payload,
            source_metadata_json={
                "_file_hash": file_hash,
                "_extraction_contract_fingerprint": legacy_contract,
                "_extraction_pipeline_version": LEGACY_EXTRACTION_PIPELINE_VERSION,
            },
        )
    )
    session.add(
        DocumentElement(
            element_id="paragraph-1",
            file_hash=file_hash,
            generation=legacy_generation,
            element_order=0,
            element_type="paragraph",
            label="paragraph",
            text="Legacy body without persisted picture rows.",
            page_start=1,
            page_end=1,
        )
    )
    await session.commit()

    stale_freshness = await document_projection_service.evaluate_document_freshness(file_hash)
    assert stale_freshness["canonical_ready"] is False
    assert stale_freshness["reason"] == "canonical_stale"

    conversion_calls: list[dict] = []
    original_enqueue = document_conversion_service.enqueue_pdf_conversion

    async def record_enqueue(**kwargs):
        conversion_calls.append(kwargs)
        return await original_enqueue(**kwargs)

    store = SimpleNamespace(exists=AsyncMock(return_value=True), read=AsyncMock(return_value=pdf_bytes))
    tokenizer = SimpleNamespace(fingerprint="tokenizer-test", identity="tokenizer-test", revision=None, effective_input_limit=512)

    monkeypatch.setattr(document_conversion_service, "enqueue_pdf_conversion", record_enqueue)
    monkeypatch.setattr(document_projection_service, "get_content_store", lambda: store)
    monkeypatch.setattr(
        document_projection_service,
        "get_file",
        AsyncMock(return_value=SimpleNamespace(file_name="fig.pdf")),
    )
    monkeypatch.setattr(document_projection_service, "resolve_embedding_tokenizer", lambda _model: (tokenizer, None))
    monkeypatch.setattr(embedding_materialization_service, "require_embedding_model_ready", AsyncMock())

    counts = await embedding_materialization_service.reconcile_thread_embedding_targets(
        sample_thread.id,
        sample_thread.embedding_model,
    )

    assert counts["documents"] == 1
    assert len(conversion_calls) == 1
    assert conversion_calls[0]["file_hash"] == file_hash
    assert conversion_calls[0]["force_rebuild"] is True

    upgraded_fingerprint = document_conversion_service.current_extraction_fingerprint(pdf_bytes)
    upgraded_generation = stable_identity("conversion", file_hash, upgraded_fingerprint)
    picture_payload, sections, elements = _picture_canonical_elements()
    picture_payload["reading_projection"] = project_sentences(picture_payload)
    source_metadata = {
        "_file_hash": file_hash,
        "_extraction_contract_fingerprint": document_conversion_service.current_extraction_contract_fingerprint(),
        "_extraction_pipeline_version": EXTRACTION_PIPELINE_VERSION,
    }

    repo = CanonicalDocumentRepository()
    claim_token = await repo.claim_conversion(
        file_hash,
        upgraded_fingerprint,
        upgraded_generation,
        force_rebuild=True,
    )
    assert claim_token
    published = await repo.complete_conversion(
        file_hash=file_hash,
        claim_token=claim_token,
        generation=upgraded_generation,
        fingerprint=upgraded_fingerprint,
        docling_version="test-docling",
        document_json=picture_payload,
        source_metadata=source_metadata,
        sections=sections,
        elements=elements,
    )
    assert published is True

    upgraded_freshness = await document_projection_service.evaluate_document_freshness(file_hash)
    assert upgraded_freshness["canonical_ready"] is True
    assert (
        dict(getattr(upgraded_freshness["canonical"], "source_metadata_json", None) or {}).get(
            "_extraction_pipeline_version"
        )
        == EXTRACTION_PIPELINE_VERSION
    )

    stored_elements = await repo.get_elements(file_hash, upgraded_generation)
    picture_rows = [row for row in stored_elements if row.element_type == "picture"]
    assert len(picture_rows) == 1
    assert picture_rows[0].text == "Figure 1: Revenue trend"


async def _get_file(value):
    return value
