"""PyMuPDF helpers for server-side PDF page and crop rendering."""

from __future__ import annotations

from typing import Mapping

import fitz

from app.services.document_visual_assets import (
    DEFAULT_RENDER_PAD,
    MAX_RENDER_PAD,
    apply_padding_to_region,
    asset_region_from_element,
    page_dimensions_from_docling,
    parse_normalized_region,
)
from app.services.document_conversion_service import _merge_page_dimensions

MAX_RENDER_DIMENSION_PX = 2048
DEFAULT_RENDER_DPI = 150
MIN_RENDER_DPI = 72
MAX_RENDER_DPI = 200


def clamp_render_dpi(value: int | None) -> int:
    if value is None:
        return DEFAULT_RENDER_DPI
    try:
        dpi = int(value)
    except (TypeError, ValueError):
        return DEFAULT_RENDER_DPI
    return max(MIN_RENDER_DPI, min(MAX_RENDER_DPI, dpi))


def clamp_render_pad(value: float | None) -> float:
    if value is None:
        return DEFAULT_RENDER_PAD
    try:
        pad = float(value)
    except (TypeError, ValueError):
        return DEFAULT_RENDER_PAD
    return max(0.0, min(MAX_RENDER_PAD, pad))


def _scale_matrix_for_max_dimension(matrix: fitz.Matrix, width: float, height: float) -> fitz.Matrix:
    longest = max(width, height)
    if longest <= MAX_RENDER_DIMENSION_PX:
        return matrix
    factor = MAX_RENDER_DIMENSION_PX / longest
    return fitz.Matrix(matrix.a * factor, matrix.b * factor, matrix.c * factor, matrix.d * factor)


def render_pdf_region_png(
    pdf_bytes: bytes,
    *,
    page_number: int,
    region: tuple[float, float, float, float] | None,
    dpi: int = DEFAULT_RENDER_DPI,
) -> tuple[bytes, int, int]:
    if page_number < 1:
        raise ValueError("page must be >= 1")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_number > doc.page_count:
            raise ValueError("page out of range")
        page = doc.load_page(page_number - 1)
        page_rect = page.rect
        if region is None:
            clip = page_rect
        else:
            x0, y0, x1, y1 = region
            clip = fitz.Rect(
                page_rect.width * x0,
                page_rect.height * y0,
                page_rect.width * x1,
                page_rect.height * y1,
            )
            if clip.is_empty or clip.width < 1 or clip.height < 1:
                raise ValueError("invalid crop region")
        scale = dpi / 72.0
        matrix = fitz.Matrix(scale, scale)
        clip_width = clip.width * scale
        clip_height = clip.height * scale
        matrix = _scale_matrix_for_max_dimension(matrix, clip_width, clip_height)
        pixmap = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
        return pixmap.tobytes("png"), pixmap.width, pixmap.height
    finally:
        doc.close()


def resolve_render_target(
    *,
    page: int | None,
    region_text: str | None,
    pad: float,
    asset_element: Mapping[str, object] | None,
    docling_json: Mapping[str, object] | None,
) -> tuple[int, tuple[float, float, float, float] | None]:
    page_dimensions = _merge_page_dimensions(page_dimensions_from_docling(docling_json))
    if asset_element is not None:
        grounded = asset_region_from_element(
            asset_element,
            page_dimensions=page_dimensions,
            pad=pad,
        )
        if grounded is None:
            raise LookupError("asset has no renderable page/bbox")
        asset_page, asset_region = grounded
        if page is not None and int(page) != asset_page:
            raise ValueError("page parameter conflicts with grounded asset page")
        if region_text:
            region = parse_normalized_region(region_text)
            return asset_page, apply_padding_to_region(region, pad)
        return asset_page, asset_region
    if page is None:
        raise ValueError("page is required when asset_id is omitted")
    page_number = int(page)
    region = parse_normalized_region(region_text) if region_text else None
    if region is not None:
        region = apply_padding_to_region(region, pad)
    return page_number, region


__all__ = [
    "clamp_render_dpi",
    "clamp_render_pad",
    "render_pdf_region_png",
    "resolve_render_target",
]