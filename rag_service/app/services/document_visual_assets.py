"""Visual asset metadata (figures/tables) and bbox helpers shared by tools and PDF render."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from app.services.document_conversion_service import (
    _bboxes_from_element_provenance,
    _merge_page_dimensions,
    _positive_dimension,
)

VISUAL_ASSET_TYPES = frozenset({"picture", "table"})
DEFAULT_RENDER_PAD = 0.025
MAX_RENDER_PAD = 0.05
_CAPTION_MAX_LEN = 240


def page_count_from_docling(docling_json: Mapping[str, Any] | None) -> int | None:
    if not isinstance(docling_json, Mapping):
        return None
    pages = docling_json.get("pages")
    if isinstance(pages, list) and pages:
        return len(pages)
    if isinstance(pages, Mapping) and pages:
        try:
            return max(int(key) for key in pages.keys())
        except (TypeError, ValueError):
            return len(pages)
    return None


def page_dimensions_from_docling(docling_json: Mapping[str, Any] | None) -> dict[int, tuple[float, float]]:
    if not isinstance(docling_json, Mapping):
        return {}
    dims: dict[int, tuple[float, float]] = {}
    pages = docling_json.get("pages")
    if isinstance(pages, list):
        for index, page in enumerate(pages, start=1):
            if not isinstance(page, Mapping):
                continue
            size = page.get("size") if isinstance(page.get("size"), Mapping) else page
            width = _positive_dimension(size.get("width") if isinstance(size, Mapping) else None)
            height = _positive_dimension(size.get("height") if isinstance(size, Mapping) else None)
            if width and height:
                dims[index] = (width, height)
    elif isinstance(pages, Mapping):
        for raw_key, page in pages.items():
            try:
                page_number = int(raw_key)
            except (TypeError, ValueError):
                continue
            if page_number <= 0 or not isinstance(page, Mapping):
                continue
            size = page.get("size") if isinstance(page.get("size"), Mapping) else page
            width = _positive_dimension(size.get("width") if isinstance(size, Mapping) else None)
            height = _positive_dimension(size.get("height") if isinstance(size, Mapping) else None)
            if width and height:
                dims[page_number] = (width, height)
    return dims


def normalize_bbox_to_unit(
    bbox: Mapping[str, Any],
    *,
    page_width: float,
    page_height: float,
) -> list[float] | None:
    try:
        x0 = float(bbox.get("x0", 0))
        y0 = float(bbox.get("y0", 0))
        x1 = float(bbox.get("x1", x0))
        y1 = float(bbox.get("y1", y0))
    except (TypeError, ValueError):
        return None
    if page_width <= 0 or page_height <= 0 or x1 <= x0 or y1 <= y0:
        return None
    return [
        max(0.0, min(1.0, x0 / page_width)),
        max(0.0, min(1.0, y0 / page_height)),
        max(0.0, min(1.0, x1 / page_width)),
        max(0.0, min(1.0, y1 / page_height)),
    ]


def primary_page_for_element(element: Mapping[str, Any]) -> int | None:
    pages = element.get("pages") or []
    if pages:
        try:
            value = int(pages[0])
            return value if value > 0 else None
        except (TypeError, ValueError):
            pass
    page_start = element.get("page_start")
    if page_start not in (None, ""):
        try:
            value = int(page_start)
            return value if value > 0 else None
        except (TypeError, ValueError):
            return None
    return None


def element_dict_from_db_row(element: Any) -> dict[str, Any]:
    provenance = []
    if hasattr(element, "provenance_json"):
        raw = getattr(element, "provenance_json", None) or {}
        provenance = list(raw.get("items") or []) if isinstance(raw, Mapping) else []
    structure = getattr(element, "structure_json", None) or {}
    return {
        "element_id": str(getattr(element, "element_id", "")),
        "element_type": str(getattr(element, "element_type", "")),
        "label": getattr(element, "label", None),
        "text": str(getattr(element, "text", "") or ""),
        "section_id": getattr(element, "section_id", None),
        "page_start": getattr(element, "page_start", None),
        "page_end": getattr(element, "page_end", None),
        "provenance": provenance,
        "pages": _pages_from_start_end(getattr(element, "page_start", None), getattr(element, "page_end", None)),
        "raw": structure.get("raw") if isinstance(structure, Mapping) else {},
    }


def _pages_from_start_end(page_start: Any, page_end: Any) -> list[int]:
    values: list[int] = []
    for raw in (page_start, page_end):
        if raw in (None, ""):
            continue
        try:
            number = int(raw)
        except (TypeError, ValueError):
            continue
        if number > 0:
            values.append(number)
    return sorted(set(values))


def visual_asset_kind(element_type: str) -> str | None:
    label = str(element_type or "").casefold()
    if label == "picture":
        return "figure"
    if label == "table":
        return "table"
    return None


def trim_caption(text: str) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= _CAPTION_MAX_LEN:
        return cleaned
    return cleaned[: _CAPTION_MAX_LEN - 1].rstrip() + "…"


def visual_asset_entry(
    element: Mapping[str, Any],
    *,
    page_dimensions: Mapping[int, tuple[float, float]],
) -> dict[str, Any] | None:
    kind = visual_asset_kind(str(element.get("element_type") or element.get("label") or ""))
    if kind is None:
        return None
    page = primary_page_for_element(element)
    if page is None:
        return None
    stamped_boxes = _bboxes_from_element_provenance(element, page_dimensions=page_dimensions)
    bbox_unit = None
    if stamped_boxes:
        primary = stamped_boxes[0]
        page_width = float(primary.get("page_width") or page_dimensions.get(page, (612.0, 792.0))[0])
        page_height = float(primary.get("page_height") or page_dimensions.get(page, (612.0, 792.0))[1])
        bbox_unit = normalize_bbox_to_unit(primary, page_width=page_width, page_height=page_height)
    entry: dict[str, Any] = {
        "asset_id": str(element.get("element_id") or ""),
        "kind": kind,
        "page": page,
        "caption": trim_caption(str(element.get("text") or "")),
    }
    if bbox_unit is not None:
        entry["bbox"] = bbox_unit
    return entry if entry["asset_id"] else None


def collect_visual_assets(
    elements: Sequence[Any],
    *,
    docling_json: Mapping[str, Any] | None,
    section_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    page_dimensions = _merge_page_dimensions(page_dimensions_from_docling(docling_json))
    assets: list[dict[str, Any]] = []
    for row in elements:
        element = row if isinstance(row, Mapping) else element_dict_from_db_row(row)
        element_type = str(element.get("element_type") or "")
        if element_type not in VISUAL_ASSET_TYPES:
            continue
        section_id = element.get("section_id")
        if section_ids is not None and section_id not in section_ids:
            continue
        entry = visual_asset_entry(element, page_dimensions=page_dimensions)
        if entry is not None:
            assets.append(entry)
    assets.sort(key=lambda item: (int(item["page"]), item["kind"], item["asset_id"]))
    return assets


def parse_normalized_region(region: str) -> tuple[float, float, float, float]:
    parts = [part.strip() for part in str(region or "").split(",")]
    if len(parts) != 4:
        raise ValueError("region must be four comma-separated numbers")
    try:
        x0, y0, x1, y1 = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
    except ValueError as exc:
        raise ValueError("region values must be numbers") from exc
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError("region coordinates must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    return x0, y0, x1, y1


def apply_padding_to_region(
    region: tuple[float, float, float, float],
    pad: float,
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = region
    pad = max(0.0, min(MAX_RENDER_PAD, float(pad)))
    return (
        max(0.0, x0 - pad),
        max(0.0, y0 - pad),
        min(1.0, x1 + pad),
        min(1.0, y1 + pad),
    )


def asset_region_from_element(
    element: Mapping[str, Any],
    *,
    page_dimensions: Mapping[int, tuple[float, float]],
    pad: float,
) -> tuple[int, tuple[float, float, float, float]] | None:
    page = primary_page_for_element(element)
    if page is None:
        return None
    stamped_boxes = _bboxes_from_element_provenance(element, page_dimensions=page_dimensions)
    if not stamped_boxes:
        return None
    primary = stamped_boxes[0]
    page_width = float(primary.get("page_width") or page_dimensions.get(page, (612.0, 792.0))[0])
    page_height = float(primary.get("page_height") or page_dimensions.get(page, (612.0, 792.0))[1])
    unit = normalize_bbox_to_unit(primary, page_width=page_width, page_height=page_height)
    if unit is None:
        return None
    region = apply_padding_to_region((unit[0], unit[1], unit[2], unit[3]), pad)
    return page, region


__all__ = [
    "VISUAL_ASSET_TYPES",
    "DEFAULT_RENDER_PAD",
    "MAX_RENDER_PAD",
    "asset_region_from_element",
    "collect_visual_assets",
    "element_dict_from_db_row",
    "page_count_from_docling",
    "page_dimensions_from_docling",
    "parse_normalized_region",
    "apply_padding_to_region",
    "primary_page_for_element",
    "visual_asset_kind",
]