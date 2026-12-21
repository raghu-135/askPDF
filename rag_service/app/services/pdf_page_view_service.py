"""Thread-scoped PDF page rendering for agent vision tools."""

from __future__ import annotations

import asyncio
import base64
from typing import Any, Mapping

from app.services.content_store import get_content_store, pdf_content_key
from app.services.document_visual_assets import VISUAL_ASSET_TYPES, element_dict_from_db_row
from app.services.document_projection_service import evaluate_document_freshness
from app.services.pdf_render_service import (
    clamp_render_dpi,
    clamp_render_pad,
    render_pdf_region_png,
    resolve_render_target,
)
from app.db.repositories.canonical_document_repo import get_canonical_document_repo

MAX_VISION_RENDERS_PER_RUN = 6
_render_counts: dict[str, int] = {}
_render_lock = asyncio.Lock()
_MAX_TRACKED_RENDER_RUNS = 512


async def consume_vision_render_slot(run_id: str) -> bool:
    """Reserve one visual render for this run; returns False when the per-run cap is exhausted."""
    run_key = str(run_id or "").strip()
    if not run_key:
        return False
    async with _render_lock:
        current = int(_render_counts.get(run_key) or 0)
        if current >= MAX_VISION_RENDERS_PER_RUN:
            return False
        _render_counts[run_key] = current + 1
        _evict_render_runs_if_needed()
        return True


async def release_vision_render_slot(run_id: str) -> None:
    """Return a reserved render slot when rendering failed before producing an image."""
    run_key = str(run_id or "").strip()
    if not run_key:
        return
    async with _render_lock:
        current = int(_render_counts.get(run_key) or 0)
        if current <= 1:
            _render_counts.pop(run_key, None)
        else:
            _render_counts[run_key] = current - 1


def finalize_vision_render_run(run_id: str | None) -> None:
    run_key = str(run_id or "").strip()
    if run_key:
        _render_counts.pop(run_key, None)


def _evict_render_runs_if_needed() -> None:
    if len(_render_counts) <= _MAX_TRACKED_RENDER_RUNS:
        return
    for stale in sorted(_render_counts)[: len(_render_counts) - _MAX_TRACKED_RENDER_RUNS]:
        _render_counts.pop(stale, None)


def reset_render_count_for_tests() -> None:
    _render_counts.clear()


async def render_document_page_png(
    *,
    thread_id: str,
    document_id: str,
    embedding_model: str | None,
    page: int | None,
    asset_id: str | None,
    region: str | None,
    dpi: int | None,
    run_id: str | None,
    pad: float | None = None,
) -> dict[str, Any]:
    """Render a scoped document PNG; shared by HTTP /render and view_pdf_page."""
    freshness = await evaluate_document_freshness(document_id, embedding_model)
    canonical = freshness.get("canonical")
    if not freshness.get("canonical_ready") or canonical is None:
        raise LookupError("Document is not ready for rendering")
    repo = get_canonical_document_repo()
    row = await repo.get(document_id)
    docling_json = (row.document_json or {}).get("docling") if row and isinstance(row.document_json, dict) else None
    asset_element: Mapping[str, object] | None = None
    if asset_id:
        elements = await repo.get_elements(document_id, canonical.generation)
        match = next((item for item in elements if str(item.element_id) == str(asset_id)), None)
        if match is None:
            raise LookupError("Visual asset not found")
        if str(match.element_type or "") not in VISUAL_ASSET_TYPES:
            raise LookupError("Visual asset not found")
        asset_element = element_dict_from_db_row(match)
    page_number, crop_region = resolve_render_target(
        page=page,
        region_text=region,
        pad=clamp_render_pad(pad),
        asset_element=asset_element,
        docling_json=docling_json if isinstance(docling_json, dict) else None,
    )
    store = get_content_store()
    key = pdf_content_key(document_id)
    if not await store.exists(key):
        raise LookupError("PDF not found")
    pdf_bytes = await store.read(key)
    png_bytes, width, height = render_pdf_region_png(
        pdf_bytes,
        page_number=page_number,
        region=crop_region,
        dpi=clamp_render_dpi(dpi),
    )
    return {
        "thread_id": thread_id,
        "document_id": document_id,
        "asset_id": asset_id,
        "page": page_number,
        "region": region,
        "width": width,
        "height": height,
        "png_bytes": png_bytes,
        "data_base64": base64.b64encode(png_bytes).decode("ascii"),
    }


__all__ = [
    "MAX_VISION_RENDERS_PER_RUN",
    "consume_vision_render_slot",
    "finalize_vision_render_run",
    "release_vision_render_slot",
    "render_document_page_png",
    "reset_render_count_for_tests",
]