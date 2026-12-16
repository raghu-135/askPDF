from unittest.mock import AsyncMock

import pytest

from app.services.canvas_v2_pipeline import compile_canvas_v2_source

_PADDING = " ".join(["word"] * 12)

_SAMPLE_CATALOG = {"src_doc_a": {"kind": "document", "file_hash": "a" * 32, "label": "Doc"}}


def _mdx_body(extra: str = "") -> str:
    return (
        f"# Report\n\nSubstantive findings across the evaluation set with enough length. {_PADDING}\n"
        f'<Cite id="src_doc_a"/>{extra}'
    )


def _valid_tsx() -> str:
    pad = " ".join(["detail"] * 12)
    return f"""import React from 'react';
import {{ Cite }} from '@askpdf/kit';
export default function Canvas() {{
  return (
    <div>
      <h1>Report</h1>
      <p>{pad}</p>
      <Cite id="src_doc_a" />
    </div>
  );
}}"""


@pytest.mark.asyncio
async def test_pipeline_accepts_valid_mdx_without_repair():
    result = await compile_canvas_v2_source(
        title="T",
        format="mdx",
        source=_mdx_body(),
        allowed_cite_ids={"src_doc_a"},
        citation_catalog=_SAMPLE_CATALOG,
        repair_fn=None,
    )
    assert result.spec is not None
    assert result.spec.format == "mdx"
    assert result.spec.compiled_script


@pytest.mark.asyncio
async def test_pipeline_uses_llm_repair_then_succeeds():
    calls = {"repair": 0}

    async def repair(*, format, source, errors):
        calls["repair"] += 1
        assert errors
        return _mdx_body()

    result = await compile_canvas_v2_source(
        title="T",
        format="mdx",
        source="# Short\n",
        allowed_cite_ids={"src_doc_a"},
        citation_catalog=_SAMPLE_CATALOG,
        repair_fn=repair,
    )
    assert calls["repair"] == 1
    assert result.spec is not None
    assert result.repaired is True


@pytest.mark.asyncio
async def test_pipeline_tsx_falls_back_to_mdx_via_llm():
    bad_tsx = _valid_tsx().replace("src_doc_a", "src_missing")

    async def repair(*, format, source, errors):
        return None

    async def fallback(*, title, tsx_source, errors):
        return _mdx_body()

    result = await compile_canvas_v2_source(
        title="T",
        format="tsx",
        source=bad_tsx,
        allowed_cite_ids={"src_doc_a"},
        citation_catalog=_SAMPLE_CATALOG,
        repair_fn=repair,
        mdx_fallback_fn=fallback,
    )
    assert result.spec is not None
    assert result.spec.format == "mdx"
    assert result.fallback_format == "mdx"


@pytest.mark.asyncio
async def test_pipeline_returns_contained_error_when_mdx_still_invalid():
    async def repair(*, format, source, errors):
        return "# Still invalid\n"

    result = await compile_canvas_v2_source(
        title="T",
        format="mdx",
        source="# bad\n",
        allowed_cite_ids={"src_doc_a"},
        citation_catalog=_SAMPLE_CATALOG,
        repair_fn=repair,
    )
    assert result.spec is None
    assert result.error_code == "invalid_canvas"
    assert result.error_message