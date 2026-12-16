from app.services.canvas_v2_validator import validate_canvas_source

_SAMPLE_CATALOG = {"src_doc_a": {"kind": "document", "file_hash": "a" * 32}}


def _allowed() -> set[str]:
    return set(_SAMPLE_CATALOG.keys())


def test_validate_mdx_accepts_substantive_canvas_with_cite():
    source = (
        "# Findings\n\n"
        "The model improved scores substantially across the benchmark suite for reviewers. "
        "<Cite id=\"src_doc_a\"/>"
    )
    result = validate_canvas_source(format="mdx", source=source, allowed_cite_ids=_allowed())
    assert result.ok
    assert "src_doc_a" in result.cite_ids


def test_validate_rejects_unknown_cite():
    source = (
        "# Title\n\n"
        "Enough body text here to pass the minimum length gate for validation in tests. "
        "<Cite id=\"src_missing\"/>"
    )
    result = validate_canvas_source(format="mdx", source=source, allowed_cite_ids=_allowed())
    assert not result.ok
    assert any("unknown cite" in err for err in result.errors)


def test_validate_rejects_fetch_in_tsx():
    pad = " ".join(["word"] * 12)
    source = (
        "import React from 'react';\n"
        f"export default function X() {{ fetch('http://evil'); return <p>{pad}</p>; }}\n"
    )
    result = validate_canvas_source(format="tsx", source=source, allowed_cite_ids=_allowed())
    assert not result.ok