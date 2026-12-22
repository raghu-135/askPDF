import pytest

from runtime_protocol.canvas_revision_context import (
    build_revision_snapshot,
    format_quoted_canvas_revisions_for_prompt,
)


def _v2_spec():
    return {
        "schema_version": 2,
        "format": "mdx",
        "title": "Baseline canvas",
        "source": "# Baseline\n\n<Cite id=\"src_a\"/>",
        "compiled_script": "/* compiled */",
        "citations": [{"cite_id": "src_a", "kind": "web", "label": "Source A", "url": "https://example.com/a"}],
    }


def test_build_revision_snapshot_v2_includes_source_format_and_cite_ids():
    spec = _v2_spec()
    snapshot = build_revision_snapshot(
        canvas_id="canvas-quoted",
        lineage_head_id="canvas-head",
        title="Baseline canvas",
        spec=spec,
    )
    assert snapshot["claim_count"] == 0
    assert snapshot["source_count"] == 1
    draft = snapshot["research_canvas_baseline"]
    assert draft["format"] == "mdx"
    assert "Baseline" in draft["source"]
    assert draft["allowed_cite_ids"] == ["src_a"]


def test_build_revision_snapshot_rejects_v1_spec():
    spec = {
        "schema_version": 1,
        "title": "Legacy",
        "sections": [{"title": "Overview", "blocks": [{"type": "stat", "value": "1", "label": "One"}]}],
    }
    with pytest.raises(ValueError, match="schema_version 2"):
        build_revision_snapshot(
            canvas_id="canvas-legacy",
            lineage_head_id="canvas-legacy",
            title="Legacy",
            spec=spec,
        )


def test_canvas_prompt_includes_v2_revision_baseline():
    snapshot = build_revision_snapshot(
        canvas_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        lineage_head_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
        title="Baseline canvas",
        spec=_v2_spec(),
    )
    section = format_quoted_canvas_revisions_for_prompt([snapshot])
    assert "Quoted canvas revision baseline" in section
    assert "supersedes_id" in section
    assert "src_a" in section