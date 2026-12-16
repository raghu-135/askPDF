from unittest.mock import AsyncMock, patch

import pytest

from app.services.canvas_v2_repair import repair_canvas_source_via_llm, regenerate_canvas_mdx_via_llm


@pytest.mark.asyncio
async def test_repair_canvas_source_via_llm_strips_fences():
    fake_llm = AsyncMock()
    fake_llm.ainvoke = AsyncMock(return_value=type("R", (), {"content": "```mdx\n# Title\n\nFixed body with enough length and a cite <Cite id=\"src_a\"/>.\n```"})())

    with patch("app.services.canvas_v2_repair.get_llm", return_value=fake_llm):
        out = await repair_canvas_source_via_llm(
            format="mdx",
            source="# bad",
            errors=["too short"],
            model_name="test-model",
            allowed_cite_ids={"src_a"},
        )
    assert out is not None
    assert "```" not in out
    assert "Fixed body" in out


@pytest.mark.asyncio
async def test_regenerate_canvas_mdx_via_llm_returns_body():
    fake_llm = AsyncMock()
    fake_llm.ainvoke = AsyncMock(return_value=type("R", (), {"content": "# MDX\n\nRegenerated findings with sufficient length. <Cite id=\"src_a\"/>"})())

    with patch("app.services.canvas_v2_repair.get_llm", return_value=fake_llm):
        out = await regenerate_canvas_mdx_via_llm(
            title="T",
            tsx_source="export default function X() {}",
            errors=["compile error"],
            model_name="test-model",
            allowed_cite_ids={"src_a"},
        )
    assert out is not None
    assert "<Cite" in out