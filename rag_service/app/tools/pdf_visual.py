"""MCP tool for visually inspecting PDF pages and Docling visual assets."""

from __future__ import annotations

from typing import Any

from app.agent.tool_contract import ToolResult, ToolMetrics, ToolTrace, ToolError
from app.models.llm_server_client import check_model_supports_vision
from app.tools.context import ToolInvocationContext
from app.tools.contracts import ViewPdfPageRequest
from runtime_protocol.mcp_media import attach_mcp_media_artifact


async def view_pdf_page(
    request: ViewPdfPageRequest,
    context: ToolInvocationContext,
    *,
    services: Any = None,
) -> ToolResult:
    tool_name = "view_pdf_page"
    trace = ToolTrace(
        tool_name=tool_name,
        thread_id=context.thread_id,
        agent_run_id=context.run_id,
        tool_call_id=context.tool_call_id,
        mcp_request_id=context.mcp_request_id,
    )
    extensions = dict(context.extensions or {})
    model_name = str(extensions.get("llm_model") or "").strip()
    if model_name:
        supports_vision = await check_model_supports_vision(model_name)
    else:
        supports_vision = True
    if not supports_vision:
        return ToolResult(
            ok=False,
            content=(
                "The active model does not support vision. "
                "Use inspect_document or read_context for text instead of view_pdf_page."
            ),
            sources=[],
            artifacts={},
            warnings=["vision_unavailable"],
            error=ToolError(
                code="vision_unavailable",
                message="Model does not support image input",
                type="VisionUnavailable",
                retryable=False,
            ),
            metrics=ToolMetrics(warning_count=1),
            trace=trace,
        )
    if not context.thread_id:
        return ToolResult(
            ok=False,
            content="Thread context is required to render PDF pages.",
            sources=[],
            artifacts={},
            warnings=["missing_thread_context"],
            error=ToolError(
                code="missing_thread_context",
                message="Missing thread id",
                type="ToolError",
                retryable=False,
            ),
            metrics=ToolMetrics(warning_count=1),
            trace=trace,
        )
    try:
        from app.services.pdf_page_view_service import consume_vision_render_slot, render_document_page_png

        if not await consume_vision_render_slot(str(context.run_id or "")):
            raise LookupError(
                "Per-run visual render limit reached (6). "
                "Use inspect_document or read_context for text instead."
            )

        rendered = await render_document_page_png(
            thread_id=str(context.thread_id),
            document_id=request.document_id,
            embedding_model=context.embedding_model,
            page=request.page,
            asset_id=request.asset_id,
            region=request.region,
            dpi=request.dpi,
            run_id=context.run_id,
        )
    except LookupError as exc:
        return ToolResult(
            ok=False,
            content=str(exc),
            sources=[],
            artifacts={},
            warnings=[],
            error=ToolError(
                code="view_pdf_page_unavailable",
                message=str(exc)[:700],
                type="LookupError",
                retryable=False,
            ),
            metrics=ToolMetrics(warning_count=0),
            trace=trace,
        )
    except ValueError as exc:
        return ToolResult(
            ok=False,
            content=str(exc),
            sources=[],
            artifacts={},
            warnings=[],
            error=ToolError(
                code="view_pdf_page_invalid",
                message=str(exc)[:700],
                type="ValueError",
                retryable=False,
            ),
            metrics=ToolMetrics(warning_count=0),
            trace=trace,
        )
    page = int(rendered["page"])
    summary = (
        f"Rendered document {request.document_id} page {page}"
        + (f" asset {request.asset_id}" if request.asset_id else "")
        + f" ({rendered['width']}×{rendered['height']} px). "
        "The PNG is attached for visual inspection."
    )
    media_meta = {
        "document_id": request.document_id,
        "page": page,
        "asset_id": request.asset_id,
        "region": request.region,
        "width": rendered["width"],
        "height": rendered["height"],
    }
    artifacts = attach_mcp_media_artifact(
        {
            "render": media_meta,
        },
        images=[
            {
                "mime_type": "image/png",
                "data_base64": rendered["data_base64"],
                "meta": media_meta,
            }
        ],
        descriptors=[media_meta],
    )
    return ToolResult(
        ok=True,
        content=summary,
        sources=[{
            "document_id": request.document_id,
            "page": page,
            "asset_id": request.asset_id,
            "kind": "pdf_render",
        }],
        artifacts=artifacts,
        warnings=[],
        metrics=ToolMetrics(result_chars=len(summary), source_count=1),
        trace=trace,
    )


__all__ = ["view_pdf_page"]