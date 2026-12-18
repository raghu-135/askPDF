from runtime_protocol.canvas_citation_catalog import (
    cite_id_for_retrieval_source,
    citation_catalog_entry_from_retrieval_source,
    citation_catalog_from_retrieval_sources,
)


def test_cite_id_prefers_chunk_source_id_over_doc_derivation():
    file_hash = "a" * 32
    source = {
        "source_id": "src_chunk_alpha",
        "file_hash": file_hash,
        "chunk_id": "c-1",
        "file_name": "paper.pdf",
        "page_start": 2,
        "sentence_ids": ["9"],
    }
    assert cite_id_for_retrieval_source(source) == "src_chunk_alpha"


def test_catalog_entry_includes_document_metadata():
    file_hash = "b" * 32
    cite_id, entry = citation_catalog_entry_from_retrieval_source({
        "source_id": "src_doc_1",
        "file_hash": file_hash,
        "file_name": "report.pdf",
        "page_start": 4,
        "sentence_ids": ["12"],
    })
    assert cite_id == "src_doc_1"
    assert entry["kind"] == "document"
    assert entry["file_hash"] == file_hash
    assert entry["document_id"] == file_hash
    assert entry["label"] == "report.pdf"
    assert entry["page"] == 4
    assert entry["sentence_id"] == 12


def test_web_catalog_uses_normalized_url_key():
    catalog = citation_catalog_from_retrieval_sources([
        {"url": "https://Example.com/paper/", "title": "Example"},
    ])
    assert any(key.startswith("web:https://example.com") for key in catalog)
    entry = next(iter(catalog.values()))
    assert entry["kind"] == "web"
    assert entry["url"].startswith("https://example.com")