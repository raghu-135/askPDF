import pytest
from unittest.mock import AsyncMock

from app.mcp.call_tool_result import call_tool_result_from_tool_result
from app.tools.context import ToolInvocationContext
from app.tools.contracts import ViewPdfPageRequest
from app.tools.pdf_visual import view_pdf_page
from app.runtime.vision_tools import filter_tools_for_model_capabilities
from app.services.pdf_page_view_service import reset_render_count_for_tests
from runtime_protocol.mcp_media import extract_mcp_transport_content_blocks


@pytest.mark.asyncio
async def test_view_pdf_page_returns_mcp_image_blocks(monkeypatch):
    reset_render_count_for_tests()
    monkeypatch.setattr("app.tools.document_scope.ensure_document_in_thread", AsyncMock())
    monkeypatch.setattr(
        "app.tools.pdf_visual.check_model_supports_vision",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        "app.services.pdf_page_view_service.render_document_page_png",
        AsyncMock(
            return_value={
                "thread_id": "t1",
                "document_id": "doc-1",
                "asset_id": None,
                "page": 3,
                "region": None,
                "width": 100,
                "height": 80,
                "png_bytes": b"png",
                "data_base64": "aGVsbG8=",
            }
        ),
    )
    request = ViewPdfPageRequest(document_id="doc-1", page=3)
    context = ToolInvocationContext(
        thread_id="t1", run_id="run-1", embedding_model="embed", extensions={"llm_model": "vision"},
    )
    result = await view_pdf_page(request, context)
    assert result.ok is True
    call = call_tool_result_from_tool_result(result)
    text, images = extract_mcp_transport_content_blocks(call.content)
    assert "page 3" in text
    assert images and images[0]["data_base64"] == "aGVsbG8="


@pytest.mark.asyncio
async def test_view_pdf_page_render_cap(monkeypatch):
    reset_render_count_for_tests()
    monkeypatch.setattr("app.tools.document_scope.ensure_document_in_thread", AsyncMock())
    monkeypatch.setattr(
        "app.tools.pdf_visual.check_model_supports_vision",
        AsyncMock(return_value=True),
    )
    render = AsyncMock(
        return_value={
            "thread_id": "t1",
            "document_id": "doc-1",
            "asset_id": None,
            "page": 1,
            "region": None,
            "width": 10,
            "height": 10,
            "png_bytes": b"x",
            "data_base64": "eA==",
        }
    )
    monkeypatch.setattr("app.services.pdf_page_view_service.render_document_page_png", render)
    context = ToolInvocationContext(
        thread_id="t1", run_id="run-cap", embedding_model="embed", extensions={"llm_model": "vision"},
    )
    for _ in range(6):
        out = await view_pdf_page(ViewPdfPageRequest(document_id="doc-1", page=1), context)
        assert out.ok
    blocked = await view_pdf_page(ViewPdfPageRequest(document_id="doc-1", page=1), context)
    assert blocked.ok is False
    assert "limit" in blocked.content.lower()


@pytest.mark.asyncio
async def test_filter_tools_removes_view_pdf_page_without_vision(monkeypatch):
    monkeypatch.setattr(
        "app.runtime.vision_tools.check_model_supports_vision",
        AsyncMock(return_value=False),
    )
    filtered = await filter_tools_for_model_capabilities(
        ["inspect_document", "view_pdf_page", "read_context"],
        model_name="text-only",
    )
    assert filtered == ["inspect_document", "read_context"]


@pytest.mark.asyncio
async def test_view_pdf_page_rejects_cross_thread_document(monkeypatch):
    reset_render_count_for_tests()
    monkeypatch.setattr(
        "app.tools.pdf_visual.check_model_supports_vision",
        AsyncMock(return_value=True),
    )

    async def fake_scoped(_context, document_id, *, services=None):
        raise PermissionError("The requested document is not linked to this thread")

    monkeypatch.setattr("app.tools.document_scope.ensure_document_in_thread", fake_scoped)
    result = await view_pdf_page(
        ViewPdfPageRequest(document_id="foreign-doc", page=1),
        ToolInvocationContext(thread_id="t1", run_id="run-1", extensions={"llm_model": "vision"}),
    )
    assert result.ok is False
    assert "not linked" in result.content


@pytest.mark.asyncio
async def test_view_pdf_page_render_failure_releases_cap_slot(monkeypatch):
    reset_render_count_for_tests()
    monkeypatch.setattr(
        "app.tools.pdf_visual.check_model_supports_vision",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr("app.tools.document_scope.ensure_document_in_thread", AsyncMock())
    render = AsyncMock(
        side_effect=[
            LookupError("PDF not found"),
            {
                "thread_id": "t1",
                "document_id": "doc-1",
                "asset_id": None,
                "page": 1,
                "region": None,
                "width": 10,
                "height": 10,
                "png_bytes": b"x",
                "data_base64": "eA==",
            },
        ]
    )
    monkeypatch.setattr("app.services.pdf_page_view_service.render_document_page_png", render)
    context = ToolInvocationContext(thread_id="t1", run_id="run-refund", embedding_model="embed", extensions={"llm_model": "vision"})
    out = await view_pdf_page(ViewPdfPageRequest(document_id="doc-1", page=1), context)
    assert out.ok is False
    success = await view_pdf_page(ViewPdfPageRequest(document_id="doc-1", page=1), context)
    assert success.ok is True


@pytest.mark.asyncio
async def test_view_pdf_page_requires_run_id(monkeypatch):
    monkeypatch.setattr(
        "app.tools.pdf_visual.check_model_supports_vision",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr("app.tools.document_scope.ensure_document_in_thread", AsyncMock())
    result = await view_pdf_page(
        ViewPdfPageRequest(document_id="doc-1", page=1),
        ToolInvocationContext(thread_id="t1", run_id=None, extensions={"llm_model": "vision"}),
    )
    assert result.ok is False
    assert "run id" in result.content.lower()


@pytest.mark.asyncio
async def test_filter_tools_hides_view_pdf_page_without_model_name(monkeypatch):
    filtered = await filter_tools_for_model_capabilities(
        ["inspect_document", "view_pdf_page"],
        model_name=None,
    )
    assert filtered == ["inspect_document"]


@pytest.mark.asyncio
async def test_view_pdf_page_text_only_model_error(monkeypatch):
    monkeypatch.setattr(
        "app.tools.pdf_visual.check_model_supports_vision",
        AsyncMock(return_value=False),
    )
    result = await view_pdf_page(
        ViewPdfPageRequest(document_id="doc-1", page=1),
        ToolInvocationContext(thread_id="t1", run_id="r1", extensions={"llm_model": "text"}),
    )
    assert result.ok is False
    assert "inspect_document" in result.content


@pytest.mark.asyncio
async def test_view_pdf_page_wraps_unexpected_render_errors(monkeypatch):
    reset_render_count_for_tests()
    monkeypatch.setattr("app.tools.document_scope.ensure_document_in_thread", AsyncMock())
    monkeypatch.setattr(
        "app.tools.pdf_visual.check_model_supports_vision",
        AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        "app.services.pdf_page_view_service.render_document_page_png",
        AsyncMock(side_effect=RuntimeError("pixmap failed")),
    )
    result = await view_pdf_page(
        ViewPdfPageRequest(document_id="doc-1", page=1),
        ToolInvocationContext(
            thread_id="t1", run_id="run-err", embedding_model="embed", extensions={"llm_model": "vision"},
        ),
    )
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "view_pdf_page_failed"
    assert "pixmap failed" in result.content