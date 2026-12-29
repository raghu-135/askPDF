from runtime_protocol.evidence import tool_result_evidence
from runtime_protocol.evidence_manifest import (
    SUBAGENT_RESULT_SUMMARY_MAX_CHARS,
    flatten_task_evidence_manifest,
    manifest_has_document_evidence,
    truncate_subagent_summary,
)
from runtime_protocol.research_gaps import augment_task_delivery_gaps, canvas_draft_grounded_in_manifest
from runtime_protocol.task_results import runtime_delivery_answer_text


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
    source_id = f"doc:{file_hash}:c-real"
    manifest = [{"source_id": source_id}]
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


def test_truncate_subagent_summary_keeps_bound():
    text = "x" * (SUBAGENT_RESULT_SUMMARY_MAX_CHARS + 500)
    assert len(truncate_subagent_summary(text)) == SUBAGENT_RESULT_SUMMARY_MAX_CHARS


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
    cite_ids = manifest_citation_id_set(manifest)
    assert f"doc:{file_hash}:c-12" in cite_ids


def test_citation_menu_rows_skip_non_citeable_artifact_ids():
    from runtime_protocol.evidence_manifest import citation_menu_rows_from_manifest

    file_hash = "c" * 32
    rows = citation_menu_rows_from_manifest([
        {
            "id": "runtime:deadbeef",
            "kind": "tool_output",
            "sha256": "abc",
            "source_refs": {
                "sources": [{"source_id": f"src_{file_hash}", "file_hash": file_hash, "chunk_id": "c-3"}],
            },
        },
    ])
    source_ids = {row["source_id"] for row in rows}
    assert "runtime:deadbeef" not in source_ids
    assert f"doc:{file_hash}:c-3" in source_ids


def persist_shaped_search_manifest(*, file_hash: str, artifact_id: str = "runtime:deadbeefcafe") -> list[dict]:
    """Manifest shape after subagent persist + product artifact reload (no top-level source_id)."""

    return [
        {
            "id": artifact_id,
            "kind": "tool_output",
            "sha256": "abc",
            "byte_size": 128,
            "provenance": {"tool_name": "search_knowledge", "profile_id": "document_researcher"},
            "source_refs": {
                "sources": [
                    {
                        "source_id": f"src_{file_hash}",
                        "file_hash": file_hash,
                        "file_name": "zephyr.pdf",
                        "chunk_id": "c-1",
                    },
                ],
            },
        },
    ]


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