from runtime_protocol.evidence import tool_result_evidence
from runtime_protocol.evidence_manifest import (
    SUBAGENT_RESULT_SUMMARY_MAX_CHARS,
    flatten_task_evidence_manifest,
    truncate_subagent_summary,
)
from runtime_protocol.research_gaps import canvas_draft_grounded_in_manifest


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