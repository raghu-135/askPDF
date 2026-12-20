"""Vision-capability helpers for runtime tool allowlists."""

from __future__ import annotations

from app.models.llm_server_client import check_model_supports_vision

VIEW_PDF_PAGE_TOOL_ID = "view_pdf_page"
VISION_GATED_TOOL_IDS = frozenset({VIEW_PDF_PAGE_TOOL_ID})


async def filter_tools_for_model_capabilities(
    allowed_tools: list[str],
    *,
    model_name: str | None,
) -> list[str]:
    """Remove vision-only tools when the active model does not support images."""
    model = str(model_name or "").strip()
    if not allowed_tools:
        return list(allowed_tools)
    if not model:
        return [tool for tool in allowed_tools if tool not in VISION_GATED_TOOL_IDS]
    gated_present = any(tool in VISION_GATED_TOOL_IDS for tool in allowed_tools)
    if not gated_present:
        return list(allowed_tools)
    if await check_model_supports_vision(model):
        return list(allowed_tools)
    return [tool for tool in allowed_tools if tool not in VISION_GATED_TOOL_IDS]


__all__ = [
    "VIEW_PDF_PAGE_TOOL_ID",
    "VISION_GATED_TOOL_IDS",
    "filter_tools_for_model_capabilities",
]