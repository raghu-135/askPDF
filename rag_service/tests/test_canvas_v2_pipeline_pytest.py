import pytest

from app.services.canvas_v2_pipeline import compile_canvas_v2_source


@pytest.mark.asyncio
async def test_tsx_fallback_to_mdx_when_invalid():
    catalog = {
        "src_x": {
            "kind": "document",
            "file_hash": "f" * 32,
            "label": "Paper",
        }
    }
    bad_tsx = "export default function Broken() { return <div"
    result = await compile_canvas_v2_source(
        title="Report",
        format="tsx",
        source=bad_tsx,
        allowed_cite_ids={"src_x"},
        citation_catalog=catalog,
        repair_fn=None,
    )
    assert result.spec is not None
    assert result.spec.format == "mdx"
    assert result.fallback_format == "mdx"


@pytest.mark.asyncio
async def test_heuristic_repair_fixes_short_mdx():
    catalog = {
        "src_x": {
            "kind": "document",
            "file_hash": "f" * 32,
            "label": "Paper",
        }
    }

    async def repair(*, format, source, errors):
        from app.services.canvas_v2_repair import heuristic_repair_canvas_source

        return heuristic_repair_canvas_source(format=format, source=source, errors=errors)

    result = await compile_canvas_v2_source(
        title="T",
        format="mdx",
        source='<Cite id="src_x"/>',
        allowed_cite_ids={"src_x"},
        citation_catalog=catalog,
        repair_fn=repair,
    )
    assert result.spec is not None
    assert result.repaired is True


@pytest.mark.asyncio
async def test_mdx_compile_resolves_citations():
    catalog = {
        "src_x": {
            "kind": "document",
            "file_hash": "f" * 32,
            "label": "Paper",
        }
    }
    source = (
        "# Summary\n\n"
        "This paragraph is long enough to satisfy the minimum canvas length requirement for validation. "
        "<Cite id=\"src_x\"/>"
    )
    result = await compile_canvas_v2_source(
        title="Summary",
        format="mdx",
        source=source,
        allowed_cite_ids={"src_x"},
        citation_catalog=catalog,
        repair_fn=None,
    )
    assert result.spec is not None
    assert len(result.spec.citations) == 1
    assert result.spec.citations[0].cite_id == "src_x"