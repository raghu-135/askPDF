import pytest

from runtime_protocol.evidence import tool_result_evidence
from runtime_protocol.evidence_manifest import (
    SUBAGENT_RESULT_SUMMARY_MAX_CHARS,
    flatten_task_evidence_manifest,
    manifest_has_document_evidence,
    validate_subagent_summary_size,
)
from runtime_protocol.research_gaps import augment_task_delivery_gaps, canvas_draft_grounded_in_manifest
from runtime_protocol.task_results import runtime_delivery_answer_text
from runtime_protocol.tests.manifest_fixtures import persist_shaped_search_manifest


def test_flatten_task_evidence_manifest_adds_source_rows():
    file_hash = "a" * 32
    manifest = [
        {
            "id": "art-1",
            "kind": "tool_output",
            "source_refs": {
                "sources": [
                    {"source_id": f"src_page1", "file_hash": file_hash, "page_start": 1},
                ],
            },
        },
    ]
    flat = flatten_task_evidence_manifest(manifest)
    assert any(row.get("id") == "art-1" for row in flat)
    assert any(row.get("source_id") == "src_page1" for row in flat)


def test_tool_result_evidence_excludes_failed_navigation_unless_explicit_gap():
    failed = {"ok": False, "content": "timeout", "trace": {"tool_name": "browser_navigate"}, "error": {}}
    packet = tool_result_evidence(failed)
    assert packet.available is False
    assert packet.explicit_gap is False


def test_canvas_draft_grounded_v2_source_cites():
    file_hash = "b" * 32
    source_id = f"src_{file_hash}"
    manifest = persist_shaped_search_manifest(file_hash=file_hash, chunk_id="c-real")
    grounded = {
        "operation": "create",
        "title": "T",
        "source": f'Evidence <Cite id="{source_id}"/> end.',
    }
    ungrounded = {
        "operation": "create",
        "title": "T",
        "source": 'Fabricated <Cite id="src_invented"/>',
    }
    assert canvas_draft_grounded_in_manifest(grounded, manifest) is True
    assert canvas_draft_grounded_in_manifest(ungrounded, manifest) is False


def test_validate_subagent_summary_size_raises_when_over_limit():
    from runtime_protocol.evidence_manifest import SubagentSummaryTooLarge

    text = "x" * (SUBAGENT_RESULT_SUMMARY_MAX_CHARS + 500)
    with pytest.raises(SubagentSummaryTooLarge):
        validate_subagent_summary_size(text)


def test_citation_aliases_include_doc_id_for_src_hash_and_chunk():
    from runtime_protocol.evidence_manifest import citation_aliases_for_source, manifest_citation_id_set

    file_hash = "d" * 32
    source = {"source_id": f"src_{file_hash}", "file_hash": file_hash, "chunk_id": "c-12"}
    aliases = citation_aliases_for_source(source)
    assert f"src_{file_hash}" in aliases
    assert f"doc:{file_hash}:c-12" in aliases
    manifest = [
        {
            "id": "art-1",
            "kind": "tool_output",
            "source_refs": {"sources": [source]},
        },
    ]
    from runtime_protocol.canvas_citation_catalog import cite_id_for_retrieval_source

    cite_ids = manifest_citation_id_set(manifest)
    assert cite_ids == {cite_id_for_retrieval_source(source).lower()}


def test_citation_menu_rows_skip_non_citeable_artifact_ids():
    from runtime_protocol.canvas_citation_catalog import cite_id_for_retrieval_source
    from runtime_protocol.evidence_manifest import citation_menu_rows_from_manifest

    file_hash = "c" * 32
    source = {"source_id": f"src_{file_hash}", "file_hash": file_hash, "chunk_id": "c-3"}
    rows = citation_menu_rows_from_manifest([
        {
            "id": "runtime:deadbeef",
            "kind": "tool_output",
            "sha256": "abc",
            "source_refs": {"sources": [source]},
        },
    ])
    source_ids = {row["source_id"] for row in rows}
    assert "runtime:deadbeef" not in source_ids
    assert cite_id_for_retrieval_source(source) in source_ids


def test_manifest_has_document_evidence_persist_shaped_tool_output():
    file_hash = "f" * 32
    manifest = persist_shaped_search_manifest(file_hash=file_hash)
    assert manifest_has_document_evidence(manifest) is True


def test_augment_delivery_gaps_no_document_read_failed_when_canvas_published():
    file_hash = "b" * 32
    manifest = persist_shaped_search_manifest(file_hash=file_hash)
    result = {
        "workflow_id": "deep_research_agent",
        "objective": "compare papers in a canvas",
        "task_canvas_published": True,
        "task_evidence_manifest": manifest,
        "runtime_task_result": {"text": "Summary with cited findings."},
    }
    gaps = augment_task_delivery_gaps(result, [])
    joined = "\n".join(gaps)
    assert "document_read_failed" not in joined


def test_runtime_delivery_answer_text_reads_runtime_task_result():
    assert runtime_delivery_answer_text({"runtime_task_result": {"text": "from runtime"}}) == "from runtime"
    assert runtime_delivery_answer_text({"final_answer": "legacy"}) == "legacy"


def test_fabricated_short_src_suffix_does_not_ground():
    file_hash = "e" * 32
    manifest = [
        {
            "id": "art-1",
            "kind": "tool_output",
            "source_refs": {
                "sources": [{"source_id": f"src_{file_hash}", "file_hash": file_hash, "chunk_id": "c-99"}],
            },
        },
    ]
    draft = {
        "operation": "create",
        "title": "Bad",
        "source": '<Cite id="src_2"/>',
    }
    assert canvas_draft_grounded_in_manifest(draft, manifest) is False