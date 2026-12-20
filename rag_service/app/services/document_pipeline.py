"""Deterministic projections from the shared Docling document.

The conversion result is intentionally a plain JSON-compatible structure.  It
can be persisted, replayed, and tested without importing a vector database or
an agent runtime.  Reading and retrieval projections consume this structure
independently.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Iterable, Mapping, Sequence


EXTRACTION_PIPELINE_VERSION = "docling-pdf-v15"
CANONICAL_SCHEMA_VERSION = "docling-canonical-v2"
RETRIEVAL_CHUNKING_VERSION = "table-pack-v10"
RETRIEVAL_SOURCE_VERSION = "document-retrieval-v3"
READING_EXCLUDED_LABELS = frozenset({
    "page_header",
    "page_footer",
    "header",
    "footer",
    "footnote",
    "caption",
})
# Optional safety cap for callers that still want a sentence ceiling.
# Default packing fills the embedding token budget inside a section.
CHUNK_MAX_SENTENCES = 64
CONTAINER_LABELS = frozenset({
    "group",
    "list",
    "ordered_list",
    "unordered_list",
    "section",
    "key_value_area",
    "form_area",
    "document_index",
    "unspecified",
})
SKIPPED_LABELS = frozenset()
STRUCTURAL_CONTEXT_TOKEN_LIMIT = 96
DEFAULT_EMBEDDING_TOKEN_LIMIT = 512
# Keep table chunks smaller than the embedding budget so ranked hits fit the tool window.
TABLE_PACK_TOKEN_LIMIT = 192
_BLOCK_BOUNDARY_LABELS = frozenset({
    "section_header",
    "title",
    "chapter_header",
    "list_item",
    "code",
    "checkbox",
    "formula",
    "table",
    "picture",
    "caption",
    "footnote",
})


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def stable_fingerprint(*values: Any) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(_json_bytes(value))
        digest.update(b"\0")
    return digest.hexdigest()


def stable_identity(*values: Any) -> str:
    return hashlib.sha256("|".join(str(value) for value in values).encode("utf-8")).hexdigest()[:32]


def stable_source_id(file_hash: str, generation: str, chunk_identity: str) -> str:
    """Return the schema-safe, model-independent citation identifier."""
    return f"src_{stable_identity('source', file_hash, generation, chunk_identity)}"


def is_valid_canonical_payload(payload: Any) -> bool:
    """Validate the minimum persisted shape required by current projections."""
    return (
        isinstance(payload, Mapping)
        and payload.get("schema_version") == CANONICAL_SCHEMA_VERSION
        and isinstance(payload.get("docling"), Mapping)
        and isinstance(payload.get("elements"), list)
        and isinstance(payload.get("sections"), list)
    )


def _ref_value(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        ref = value.get("$ref") or value.get("self_ref")
        return str(ref) if ref else None
    return None


def _pages_from_provenance(value: Any) -> list[int]:
    pages: set[int] = set()
    for prov in value if isinstance(value, list) else []:
        if not isinstance(prov, Mapping):
            continue
        try:
            page = int(prov.get("page_no"))
        except (TypeError, ValueError):
            continue
        if page > 0:
            pages.add(page)
    return sorted(pages)


def _provenance_entries_from_item(item: Mapping[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for prov in item.get("prov") or []:
        if isinstance(prov, Mapping) and prov.get("bbox"):
            entries.append(dict(prov))
    return entries


def _alignment_markers_from_raw(
    raw: Mapping[str, Any],
    collections: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    markers: list[str] = []
    marker = raw.get("marker")
    if marker not in (None, ""):
        markers.append(str(marker))
    for child in raw.get("children") or []:
        ref = _ref_value(child)
        if ref and ref in collections:
            markers.extend(_alignment_markers_from_raw(collections[ref], collections))
    return markers


def _docling_collections(docling_json: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        f"#/{name}/{index}": item
        for name in ("texts", "tables", "pictures", "groups", "key_value_items", "formulas")
        for index, item in enumerate(docling_json.get(name) or [])
        if isinstance(item, Mapping)
    }


def _picture_caption_from_raw(
    raw: Mapping[str, Any],
    collections: Mapping[str, Mapping[str, Any]],
) -> str:
    parts: list[str] = []
    for caption in raw.get("captions") or []:
        ref = _ref_value(caption)
        if not ref or ref not in collections:
            continue
        text = _text_for_raw_item(collections[ref])
        if text:
            parts.append(text)
    return " ".join(parts).strip()


def _text_for_raw_item(item: Mapping[str, Any]) -> str:
    table_label = str(item.get("label") or "") == "table"
    table_caption = ""
    for key in ("text", "orig", "caption", "content"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            if not table_label:
                return value.strip()
            table_caption = value.strip()
            break
    if table_label:
        structure = _table_structure_for_raw_item(item)
        if structure["headers"] or structure["rows"]:
            lines: list[str] = []
            if table_caption:
                lines.append(table_caption)
            if structure["headers"]:
                lines.append("Table headers: " + " | ".join(value or f"Column {index + 1}" for index, value in enumerate(structure["headers"])))
            data_index = 0
            header_rows = set(structure.get("header_rows") or [])
            for row_index, row in enumerate(structure["rows"]):
                if row_index in header_rows:
                    continue
                data_index += 1
                lines.append(f"Row {data_index}: " + _table_row_render(structure["headers"], row, row_index, structure.get("cells") or []))
            return "\n".join(lines).strip()
        if table_caption:
            return table_caption
        return json.dumps(item.get("data") or item, ensure_ascii=False, sort_keys=True)
    return ""


def _cell_text(value: Any) -> str:
    if isinstance(value, Mapping):
        for key in ("text", "value", "content", "label"):
            if value.get(key) not in (None, ""):
                return str(value[key]).strip()
        return ""
    return str(value or "").strip()


def _table_row_render(
    headers: Sequence[str],
    row: Sequence[str],
    row_index: int,
    cells: Sequence[Mapping[str, Any]],
) -> str:
    """Render explicit header/value pairs while respecting merged cells."""
    def _normalize_scientific_in_cell(text: str) -> str:
        """Convert patterns like '2.3 · 1019' or '2.3 x 1019' to '2.3 × 10^19'."""
        value = str(text or "").strip()
        # Already normalized: '10^NN' present
        if re.search(r"\b10\s*\^\s*\d{1,3}\b", value):
            return re.sub(r"\b10\s*\^\s*(\d{1,3})\b", r"10^\1", value)
        # Convert '·'/'x'/'×' followed by 10xx variants inside the same cell
        m = re.search(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*[×xX·]\s*10\s*(?:\^\s*)?(\d{1,3})\s*$", value)
        if m:
            return f"{m.group(1)} × 10^{m.group(2)}"
        # Convert '·'/'x'/'×' followed by a flattened superscript like 1019
        m = re.search(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*[×xX·]\s*(10)(\d{1,3})\s*$", value)
        if m:
            return f"{m.group(1)} × 10^{m.group(3)}"
        return value

    def _label_group_base(label: str) -> str:
        """Common prefix for split column headers like 'Metric/EN-DE' and 'Metric/EN-FR'."""
        parts = [part.strip() for part in str(label or "").split("/") if part.strip()]
        return parts[0] if parts else str(label or "").strip()

    def _combine_split_scientific_pair(
        index: int, labels: Sequence[str], values: Sequence[str]
    ) -> tuple[bool, str, str, int]:
        """
        Detect 'mantissa ·' in values[index] and '1019' in values[index+1] and return a combined
        (label, value) that spans both columns. Returns (combined, label, value, span).
        """
        if index + 1 >= len(values):
            return False, "", "", 1
        left = str(values[index] or "").strip()
        right = str(values[index + 1] or "").strip()
        if not left or not right:
            return False, "", "", 1
        # Incomplete mantissa in the left cell: '2.3 ·' or '2.3 ×'
        if not re.match(r"^\s*[0-9]+(?:\.[0-9]+)?\s*[×xX·]\s*$", left):
            return False, "", "", 1
        # Right cell contains a flattened power like 1019, or explicit 10^19
        exp = None
        m = re.match(r"^\s*10\s*\^\s*(\d{1,3})\s*$", right)
        if m:
            exp = m.group(1)
        else:
            m = re.match(r"^\s*10(\d{1,3})\s*$", right)
            if m:
                exp = m.group(1)
        if exp is None:
            return False, "", "", 1
        mantissa = re.sub(r"[×xX·]\s*$", "", left).strip()
        # Build a combined label from the adjacent headers to reflect the colspan
        label = " / ".join(labels[index:index + 2])
        value = f"{mantissa} × 10^{exp}"
        return True, label, value, 2

    width = max(
        len(headers),
        len(row),
        max(
            (
                int(cell.get("col", 0)) + int(cell.get("col_span", 1))
                for cell in cells
                if int(cell.get("row", -1)) <= row_index < int(cell.get("row", -1)) + int(cell.get("row_span", 1))
            ),
            default=0,
        ),
    )
    values = [_normalize_scientific_in_cell(str(row[index]).strip() if index < len(row) else "") for index in range(width)]
    labels = [str(headers[index]).strip() or f"Column {index + 1}" for index in range(width)]
    rendered: list[str] = []
    covered: set[int] = set()
    for index in range(width):
        if index in covered:
            continue
        merged = next(
            (
                cell for cell in cells
                if int(cell.get("row", -1)) <= row_index < int(cell.get("row", -1)) + int(cell.get("row_span", 1))
                and int(cell.get("col", -1)) == index
            ),
            None,
        )
        span = max(1, int(merged.get("col_span", 1))) if merged is not None else 1
        # Preserve explicit multi-column spans from Docling first.
        if merged is not None and span > 1:
            label = " / ".join(labels[index:index + span])
            value = _normalize_scientific_in_cell(str(merged.get("text") or values[index]).strip())
            rendered.append(f"{label}: {value}")
            covered.update(range(index, min(width, index + span)))
            continue
        # Treat an implied colspan=2 when scientific notation was split across sibling cells
        combined, label, value, span = _combine_split_scientific_pair(index, labels, values)
        if combined:
            rendered.append(f"{labels[index]}: {value}")
            if index + 1 < width:
                rendered.append(f"{labels[index + 1]}: {value}")
            covered.update(range(index, min(width, index + span)))
            continue
        # Treat a complete scientific value sitting under the left column with an empty sibling
        # that shares the same header base as an implied colspan=2.
        if (
            index + 1 < width
            and index + 1 not in covered
            and _label_group_base(labels[index]) == _label_group_base(labels[index + 1])
            and values[index]
            and not values[index + 1]
            and re.match(r"^\s*[0-9]+(?:\.[0-9]+)?\s*[×xX·]\s*10(?:\^\s*)?\d{1,3}\s*$", values[index])
        ):
            rendered.append(f"{labels[index]}: {values[index]}")
            rendered.append(f"{labels[index + 1]}: {values[index]}")
            covered.update(range(index, index + 2))
            continue
        # Fall back to a single-cell value (normalized) when no coalescing applies.
        if merged is not None:
            label = labels[index]
            value = _normalize_scientific_in_cell(str(merged.get("text") or values[index]).strip())
            rendered.append(f"{label}: {value}")
            covered.add(index)
            continue
        rendered.append(f"{labels[index]}: {values[index]}")
    return " | ".join(rendered)


def _table_structure_for_raw_item(item: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize native Docling table cells without inventing structure."""
    data = item.get("data") if isinstance(item.get("data"), Mapping) else {}
    if isinstance(data.get("table_cells"), list):
        raw_cells = list(data["table_cells"])
    elif isinstance(data.get("grid"), list):
        raw_cells = [cell for row in data["grid"] if isinstance(row, list) for cell in row]
    else:
        raw_cells = []

    cells: list[dict[str, Any]] = []
    for raw_cell in raw_cells:
        if not isinstance(raw_cell, Mapping):
            raise ValueError("Docling table grid contains a non-native cell")
        try:
            row_start = int(raw_cell["start_row_offset_idx"])
            row_end = int(raw_cell["end_row_offset_idx"])
            col_start = int(raw_cell["start_col_offset_idx"])
            col_end = int(raw_cell["end_col_offset_idx"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Docling table cell is missing native offset coordinates") from exc
        if row_start < 0 or col_start < 0 or row_end <= row_start or col_end <= col_start:
            raise ValueError("Docling table cell has invalid native offset coordinates")
        cells.append({
            "row": row_start,
            "col": col_start,
            "row_end": row_end,
            "col_end": col_end,
            "row_span": row_end - row_start,
            "col_span": col_end - col_start,
            "text": _cell_text(raw_cell),
            "column_header": bool(raw_cell.get("column_header")),
            "row_header": bool(raw_cell.get("row_header")),
            "row_section": bool(raw_cell.get("row_section")),
        })

    width = max(int(data.get("num_cols") or 0), max((cell["col_end"] for cell in cells), default=0))
    height = max(int(data.get("num_rows") or 0), max((cell["row_end"] for cell in cells), default=0))
    rows = [["" for _ in range(width)] for _ in range(height)]
    for cell in cells:
        rows[cell["row"]][cell["col"]] = cell["text"]

    header_rows = sorted({row for cell in cells if cell["column_header"] for row in range(cell["row"], cell["row_end"])})
    headers = ["" for _ in range(width)]
    for cell in cells:
        if not cell["column_header"]:
            continue
        for col in range(cell["col"], cell["col_end"]):
            headers[col] = "/".join(part for part in (headers[col], cell["text"]) if part)

    return {
        "headers": headers,
        "rows": rows,
        "cells": cells,
        "header_rows": header_rows,
        "num_rows": height,
        "num_cols": width,
    }


def _exported_child_refs(item: Mapping[str, Any], collections: Mapping[str, Mapping[str, Any]]) -> list[str]:
    refs: list[str] = []
    for child in item.get("children") or []:
        ref = _ref_value(child)
        if ref and ref in collections:
            refs.append(ref)
    return refs


def _is_container_ref(ref: str, item: Mapping[str, Any]) -> bool:
    label = str(item.get("label") or "").strip().casefold()
    return ref.startswith("#/groups/") or label in CONTAINER_LABELS


def _mark_descendants_seen(
    ref: str,
    collections: Mapping[str, Mapping[str, Any]],
    seen: set[str],
) -> None:
    stack = [ref]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        item = collections.get(current)
        if item is None:
            continue
        stack.extend(_exported_child_refs(item, collections))


def _collapsed_container_item(
    parent: Mapping[str, Any],
    child_refs: Sequence[str],
    collections: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Join sibling word/line texts into one block when a container has no own text."""
    parts: list[str] = []
    pages: list[int] = []
    provenance: list[dict[str, Any]] = []
    alignment_markers: list[str] = []
    for ref in child_refs:
        child = collections[ref]
        if ref.startswith("#/tables/") or str(child.get("label") or "").casefold() in {"table", "picture"}:
            return None
        if _exported_child_refs(child, collections) and _is_container_ref(ref, child):
            return None
        text = _text_for_raw_item(child)
        if text:
            parts.append(text)
        pages.extend(_pages_from_provenance(child.get("prov")))
        provenance.extend(_provenance_entries_from_item(child))
        alignment_markers.extend(_alignment_markers_from_raw(child, collections))
    if not parts:
        return None
    collapsed = dict(parent)
    joined = " ".join(parts)
    collapsed["text"] = joined
    collapsed["orig"] = joined
    label = str(collapsed.get("label") or "").strip().casefold()
    if label in CONTAINER_LABELS or not label:
        collapsed["label"] = "text"
    if provenance:
        collapsed["prov"] = provenance
    elif pages and not collapsed.get("prov"):
        collapsed["prov"] = [{"page_no": page} for page in sorted(set(pages))]
    if alignment_markers:
        collapsed["_alignment_markers"] = alignment_markers
    return collapsed


def _is_mergeable_word_crumb(
    ref: str,
    item: Mapping[str, Any],
    collections: Mapping[str, Mapping[str, Any]],
) -> bool:
    """True when a leaf is a short token that should join with sibling crumbs."""
    label = str(item.get("label") or "").strip().casefold()
    if (
        label in SKIPPED_LABELS
        or label in _BLOCK_BOUNDARY_LABELS
        or ref.startswith("#/tables/")
        or ref.startswith("#/pictures/")
        or ref.startswith("#/formulas/")
        or _is_container_ref(ref, item)
    ):
        return False
    nested = [
        child
        for child in _exported_child_refs(item, collections)
        if child.startswith("#/tables/")
        or child.startswith("#/groups/")
        or _is_container_ref(child, collections[child])
    ]
    if nested:
        return False
    text = _text_for_raw_item(item)
    if not text or any(mark in text for mark in ".!?"):
        return False
    words = text.split()
    return 1 <= len(words) <= 4 and len(text) <= 48


def _merged_word_crumb_item(
    refs: Sequence[str],
    collections: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    parts: list[str] = []
    pages: list[int] = []
    provenance: list[dict[str, Any]] = []
    alignment_markers: list[str] = []
    first = collections[refs[0]]
    for ref in refs:
        item = collections[ref]
        text = _text_for_raw_item(item)
        if text:
            parts.append(text)
        pages.extend(_pages_from_provenance(item.get("prov")))
        provenance.extend(_provenance_entries_from_item(item))
        alignment_markers.extend(_alignment_markers_from_raw(item, collections))
    merged = dict(first)
    joined = " ".join(parts)
    merged["text"] = joined
    merged["orig"] = joined
    merged["label"] = "text"
    if provenance:
        merged["prov"] = provenance
    elif pages:
        merged["prov"] = [{"page_no": page} for page in sorted(set(pages))]
    if alignment_markers:
        merged["_alignment_markers"] = alignment_markers
    return merged


def _table_export_identity(element: Mapping[str, Any]) -> str:
    structure = element.get("table_structure") if isinstance(element.get("table_structure"), Mapping) else {}
    return json.dumps(
        {"headers": structure.get("headers") or [], "rows": structure.get("rows") or []},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _iter_exported_items(docling_json: Mapping[str, Any]) -> Iterable[tuple[str, Mapping[str, Any]]]:
    """Yield block-level body items, skipping word/line children and empty groups."""
    seen: set[str] = set()
    collections = {
        f"#/{name}/{index}": item
        for name in ("texts", "tables", "pictures", "groups", "key_value_items", "formulas")
        for index, item in enumerate(docling_json.get(name) or [])
        if isinstance(item, Mapping)
    }

    def consider(ref: str) -> Iterable[tuple[str, Mapping[str, Any]]]:
        if ref in seen or ref not in collections:
            return
        item = collections[ref]
        label = str(item.get("label") or "").strip().casefold()
        child_refs = _exported_child_refs(item, collections)
        if label in SKIPPED_LABELS:
            _mark_descendants_seen(ref, collections, seen)
            return
        if ref.startswith("#/pictures/") or label == "picture":
            seen.add(ref)
            for child in child_refs:
                _mark_descendants_seen(child, collections, seen)
            for caption in item.get("captions") or []:
                caption_ref = _ref_value(caption)
                if caption_ref:
                    _mark_descendants_seen(caption_ref, collections, seen)
            yield ref, item
            return
        if ref.startswith("#/tables/") or label == "table":
            seen.add(ref)
            for child in child_refs:
                _mark_descendants_seen(child, collections, seen)
            yield ref, item
            return
        if ref.startswith("#/formulas/") or label == "formula":
            seen.add(ref)
            for child in child_refs:
                _mark_descendants_seen(child, collections, seen)
            yield ref, item
            return
        text = _text_for_raw_item(item)
        nested_structure = [
            child
            for child in child_refs
            if child.startswith("#/tables/")
            or child.startswith("#/groups/")
            or _is_container_ref(child, collections[child])
        ]
        if child_refs and (not text or _is_container_ref(ref, item)):
            if not nested_structure:
                collapsed = _collapsed_container_item(item, child_refs, collections)
                if collapsed is not None:
                    seen.add(ref)
                    for child in child_refs:
                        _mark_descendants_seen(child, collections, seen)
                    yield ref, collapsed
                    return
            seen.add(ref)
            for child in child_refs:
                yield from consider(child)
            return
        if text or label in {"section_header", "title", "chapter_header", "list_item", "caption", "footnote", "text", "code", "checkbox", "paragraph"}:
            seen.add(ref)
            for child in child_refs:
                _mark_descendants_seen(child, collections, seen)
            yield ref, item
            return
        seen.add(ref)
        for child in child_refs:
            yield from consider(child)

    def emit_crumb_group(refs: list[str]) -> Iterable[tuple[str, Mapping[str, Any]]]:
        if not refs:
            return
        if len(refs) == 1:
            yield from consider(refs[0])
            return
        for ref in refs:
            item = collections.get(ref)
            if item is None:
                continue
            seen.add(ref)
            for child in _exported_child_refs(item, collections):
                _mark_descendants_seen(child, collections, seen)
        yield refs[0], _merged_word_crumb_item(refs, collections)

    def walk(node: Any) -> Iterable[tuple[str, Mapping[str, Any]]]:
        if isinstance(node, Mapping) and "$ref" in node:
            yield from consider(str(node["$ref"]))
            return
        if not isinstance(node, Mapping):
            return
        pending: list[str] = []
        for child in node.get("children") or []:
            child_ref = _ref_value(child) if isinstance(child, Mapping) else ""
            if (
                child_ref
                and child_ref not in seen
                and child_ref in collections
                and _is_mergeable_word_crumb(child_ref, collections[child_ref], collections)
            ):
                pending.append(child_ref)
                continue
            yield from emit_crumb_group(pending)
            pending = []
            yield from walk(child)
        yield from emit_crumb_group(pending)

    yield from walk(docling_json.get("body") or {})
    for ref, item in collections.items():
        if ref not in seen:
            yield from consider(ref)


def build_canonical_payload(
    docling_document: Any,
    *,
    filename: str,
    source_metadata: Mapping[str, Any] | None = None,
    document_identity: str | None = None,
) -> dict[str, Any]:
    """Serialize a Docling document plus normalized structural elements."""
    exported = docling_document.export_to_dict()
    collections = _docling_collections(exported)
    elements: list[dict[str, Any]] = []
    for order, (ref, raw) in enumerate(_iter_exported_items(exported)):
        label = str(raw.get("label") or "unspecified")
        pages = _pages_from_provenance(raw.get("prov"))
        text = _text_for_raw_item(raw)
        if label == "picture" and not text:
            text = _picture_caption_from_raw(raw, collections)
        elements.append(
            {
                "source_ref": ref,
                "element_id": stable_identity("element", document_identity or filename, ref),
                "element_order": order,
                "element_type": label,
                "label": label,
                "text": text,
                "pages": pages,
                "provenance": raw.get("prov") or [],
                "parent_ref": _ref_value(raw.get("parent")),
                "paragraph_ref": _ref_value(raw.get("paragraph") or raw.get("paragraph_ref")),
                "raw": dict(raw),
                "table_structure": _table_structure_for_raw_item(raw) if label == "table" else None,
            }
        )

    deduped: list[dict[str, Any]] = []
    for item in elements:
        if (
            item["label"] == "table"
            and deduped
            and deduped[-1]["label"] == "table"
            and _table_export_identity(item) == _table_export_identity(deduped[-1])
        ):
            continue
        item["element_order"] = len(deduped)
        deduped.append(item)
    elements = deduped

    element_ids_by_ref = {item["source_ref"]: item["element_id"] for item in elements}
    for item in elements:
        parent_ref = item.get("parent_ref")
        item["parent_element_id"] = element_ids_by_ref.get(parent_ref) if parent_ref else None
        paragraph_ref = item.get("paragraph_ref")
        item["paragraph_id"] = element_ids_by_ref.get(paragraph_ref) if paragraph_ref else None

    return {
        "schema_version": CANONICAL_SCHEMA_VERSION,
        "filename": filename,
        "docling": exported,
        "elements": elements,
        "source_metadata": dict(source_metadata or {}),
    }


def _section_header(element: Mapping[str, Any]) -> bool:
    return str(element.get("element_type") or "") in {"title", "section_header", "chapter_header"}


def derive_hierarchy(payload: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a conservative heading hierarchy; do not invent missing ancestry."""
    sections: list[dict[str, Any]] = []
    elements: list[dict[str, Any]] = []
    stack: list[dict[str, Any]] = []
    for element in payload.get("elements") or []:
        item = dict(element)
        if _section_header(item):
            raw_level = (item.get("raw") or {}).get("level")
            # Docling does not expose a reliable heading depth in every PDF.
            # Preserve a flat sequence when it does not; never infer ancestry
            # from the number of headings seen so far.
            level = raw_level if isinstance(raw_level, int) and raw_level > 0 else 1
            if level == 1 and not isinstance(raw_level, int):
                stack.clear()
            while stack and stack[-1]["level"] >= level:
                stack.pop()
            parent = stack[-1] if stack else None
            path = [*(parent["heading_path"] if parent else []), str(item.get("text") or "").strip()]
            section = {
                "section_id": stable_identity("section", item.get("element_id")),
                "section_order": len(sections),
                "level": level,
                "title": str(item.get("text") or "").strip(),
                "parent_section_id": parent["section_id"] if parent else None,
                "heading_path": path,
                "element_ids": [],
                "pages": list(item.get("pages") or []),
            }
            sections.append(section)
            stack.append(section)
        current = stack[-1] if stack else None
        if current:
            current["element_ids"].append(item["element_id"])
            current["pages"] = sorted(set([*current.get("pages", []), *(item.get("pages") or [])]))
            item["section_id"] = current["section_id"]
            item["heading_path"] = list(current["heading_path"])
        else:
            item["section_id"] = None
            item["heading_path"] = []
        elements.append(item)
    return sections, elements


class SentencePipelineUnavailableError(RuntimeError):
    """Raised when the configured sentence model cannot be loaded."""


@lru_cache(maxsize=1)
def _sentence_nlp() -> Any:
    try:
        import spacy
        nlp = spacy.load("en_core_web_sm")
        if "sentencizer" not in nlp.pipe_names and "parser" not in nlp.pipe_names and "senter" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp
    except Exception as exc:
        raise SentencePipelineUnavailableError(
            "spaCy model 'en_core_web_sm' is required and must load successfully"
        ) from exc


def sentence_pipeline_identity() -> str:
    """Return an identity only after the configured model has loaded."""
    _sentence_nlp()
    return "en_core_web_sm:loaded"


def _default_sentence_split(text: str) -> list[str]:
    doc = _sentence_nlp()(text)
    return [span.text.strip() for span in doc.sents if span.text.strip()]


def _raw_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return value.get("value")
    return value


def reading_element_policy(element: Mapping[str, Any]) -> bool:
    """Return whether an element belongs in the speech/reading projection."""
    label = str(element.get("label") or element.get("element_type") or "").strip().casefold()
    if label in READING_EXCLUDED_LABELS or label == "picture":
        return False
    raw = element.get("raw") if isinstance(element.get("raw"), Mapping) else {}
    content_layer = str(_raw_value(raw.get("content_layer")) or "").casefold()
    if content_layer == "furniture":
        return False
    parent_ref = str(element.get("parent_ref") or raw.get("parent") or "").casefold()
    return "picture" not in parent_ref


def _element_tags(element: Mapping[str, Any], element_type: str) -> tuple[list[str], dict[str, str]]:
    raw = element.get("raw") if isinstance(element.get("raw"), Mapping) else {}
    candidates = [(element_type, "docling_label")]
    label = str(element.get("label") or "").strip()
    if label and label != element_type:
        candidates.append((label, "docling_label"))
    content_layer = str(_raw_value(raw.get("content_layer")) or "").strip()
    if content_layer:
        candidates.append((f"content_layer:{content_layer}", "docling_content_layer"))
    if element_type in {"title", "section_header", "chapter_header"}:
        candidates.append(("heading", "canonical_structure"))
    if element_type == "table":
        candidates.append(("tabular", "canonical_structure"))
    if element_type == "picture":
        candidates.append(("figure", "canonical_structure"))
    tags: list[str] = []
    provenance: dict[str, str] = {}
    for tag, source in candidates:
        if tag and tag not in provenance:
            tags.append(tag)
            provenance[tag] = source
    return tags, provenance


def _table_header_line(item: Mapping[str, Any]) -> str:
    caption = str(item.get("table_caption") or "").strip()
    headers = str(item.get("table_headers") or "").strip()
    parts = [part for part in (caption, f"Table headers: {headers}" if headers else "") if part]
    return "\n".join(parts)


def _group_body(items: Sequence[Mapping[str, Any]]) -> str:
    if not items:
        return ""
    if items[0].get("table_id"):
        header = _table_header_line(items[0])
        rows = "\n".join(str(item.get("text") or "").strip() for item in items if str(item.get("text") or "").strip())
        return f"{header}\n{rows}".strip() if header else rows
    return " ".join(str(item.get("text") or "").strip() for item in items if str(item.get("text") or "").strip()).strip()


def _table_caption_from_element_text(text: str) -> str:
    for line in str(text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("Table headers:") or stripped.startswith("Row "):
            return ""
        return stripped
    return ""


def project_sentences(
    payload: Mapping[str, Any],
    *,
    sentence_splitter: Callable[[str], Sequence[str]] | None = None,
    element_policy: Callable[[Mapping[str, Any]], bool] | None = reading_element_policy,
) -> list[dict[str, Any]]:
    """Project canonical text into stable, provenance-bearing sentences.

    Every text element receives a dense catalog ``id``. ``readable`` reflects
    ``reading_element_policy``; TTS skips non-readable rows without renumbering.
    ``element_policy`` is retained for tests only and no longer drops elements.
    """
    splitter = sentence_splitter or _default_sentence_split
    sentences: list[dict[str, Any]] = []
    for element in payload.get("elements") or []:
        text = str(element.get("text") or "").strip()
        if not text:
            continue
        element_type = str(element.get("element_type") or element.get("label") or "text")
        if element_type == "picture":
            continue
        tags, tag_provenance = _element_tags(element, element_type)
        table_id = element.get("element_id") if element_type == "table" else None
        # A generic parent is usually a Docling group/section, not a paragraph.
        # Keep each text element as an independent packing boundary unless the
        # canonical payload contains an explicit paragraph relation.
        paragraph_id = element.get("paragraph_id") or element.get("paragraph_ref") or element.get("element_id")
        table_structure = element.get("table_structure") if element_type == "table" else None
        table_rows: list[dict[str, Any]] = []
        if isinstance(table_structure, Mapping):
            headers = [str(value).strip() for value in table_structure.get("headers") or []]
            cells = [dict(value) for value in table_structure.get("cells") or [] if isinstance(value, Mapping)]
            header_rows = set(table_structure.get("header_rows") or [])
            data_index = 0
            for grid_row_index, row in enumerate(table_structure.get("rows") or []):
                if grid_row_index in header_rows:
                    continue
                values = [str(value).strip() for value in row]
                if not any(values):
                    continue
                data_index += 1
                header_text = " | ".join(value or f"Column {index + 1}" for index, value in enumerate(headers))
                row_text = _table_row_render(headers, values, grid_row_index, cells)
                row_prefix = f"Row {data_index}: "
                row_cells = [
                    f"{element.get('element_id')}:cell:{cell_index}"
                    for cell_index, cell in enumerate(cells)
                    if int(cell.get("row", -1)) <= grid_row_index < int(cell.get("row", -1)) + int(cell.get("row_span", 1))
                ]
                table_rows.append({
                    "text": f"{row_prefix}{row_text}",
                    "table_row_id": f"{element.get('element_id')}:row:{data_index}",
                    "table_headers": header_text,
                    "table_caption": _table_caption_from_element_text(text),
                    "table_row_prefix": row_prefix,
                    "table_row_body": row_text,
                    "table_cell_ids": row_cells,
                })
        projected = table_rows or [{"text": sentence, "table_row_id": None} for sentence in splitter(text)]
        search_cursor = 0
        for local_index, item in enumerate(projected):
            sentence_text = item["text"]
            table_row_id = item.get("table_row_id")
            sentence_text = str(sentence_text).strip()
            if not sentence_text:
                continue
            start = text.find(sentence_text, search_cursor)
            if start >= 0:
                search_cursor = start + len(sentence_text)
            sentence_id = len(sentences)
            readable = reading_element_policy(element)
            if element_policy is not None and element_policy is not reading_element_policy:
                readable = bool(element_policy(element))
            sentences.append(
                {
                    "id": sentence_id,
                    "readable": readable,
                    "text": sentence_text,
                    "label": element.get("label") or element.get("element_type") or "text",
                    "element_type": element_type,
                    "page": (element.get("pages") or [None])[0],
                    "pages": list(element.get("pages") or []),
                    "source_element_ids": [element["element_id"]],
                    "source_element_refs": [element.get("source_ref")] if element.get("source_ref") else [],
                    "source_spans": (
                        [{"element_id": element["element_id"], "start": start, "end": start + len(sentence_text)}]
                        if start >= 0 else []
                    ),
                    "section_id": element.get("section_id"),
                    "paragraph_id": paragraph_id,
                    "table_id": table_id,
                    "table_row_id": table_row_id,
                    "table_headers": item.get("table_headers"),
                    "table_caption": item.get("table_caption"),
                    "table_row_prefix": item.get("table_row_prefix"),
                    "table_row_body": item.get("table_row_body"),
                    "table_cell_ids": list(item.get("table_cell_ids") or []),
                    "tags": tags,
                    "tag_provenance": tag_provenance,
                    "heading_path": list(element.get("heading_path") or []),
                    "alignment_precision": "synthetic" if table_row_id and start < 0 else "coarse",
                    "bboxes": [],
                    "bbox": None,
                    "page_width": None,
                    "page_height": None,
                    "local_index": local_index,
                }
            )
    return sentences


@dataclass(frozen=True)
class TokenCounter:
    count: Callable[[str], int]
    split: Callable[[str, int], Sequence[str]]
    split_with_spans: Callable[[str, int], Sequence[tuple[str, int, int]]] | None = None


def _context_prefix(document_title: str | None, heading_path: Sequence[str], counter: TokenCounter) -> str:
    """Build a bounded prefix that always carries document identity."""
    title = str(document_title or "Untitled document").strip() or "Untitled document"
    title_budget = max(1, STRUCTURAL_CONTEXT_TOKEN_LIMIT - counter.count("Document: "))
    title_parts = list(counter.split(title, title_budget))
    title_fragment = title_parts[0] if title_parts else ""
    while title_fragment and counter.count(f"Document: {title_fragment}") > STRUCTURAL_CONTEXT_TOKEN_LIMIT:
        low, high = 1, len(title_fragment) - 1
        best = ""
        while low <= high:
            middle = (low + high) // 2
            candidate = title_fragment[:middle].rstrip()
            if candidate and counter.count(f"Document: {candidate}") <= STRUCTURAL_CONTEXT_TOKEN_LIMIT:
                best = candidate
                low = middle + 1
            else:
                high = middle - 1
        title_fragment = best
    if not title_fragment:
        raise ValueError("tokenizer cannot fit a document title in the structural context budget")
    prefix = f"Document: {title_fragment}"
    clean_path = [str(value).strip() for value in heading_path if str(value).strip()]
    for start in range(len(clean_path)):
        candidate = f"{prefix}\nSection: {' > '.join(clean_path[start:])}"
        if counter.count(candidate) <= STRUCTURAL_CONTEXT_TOKEN_LIMIT:
            prefix = candidate
            break
    return prefix


def pack_retrieval_chunks(
    sentences: Sequence[Mapping[str, Any]],
    *,
    token_counter: TokenCounter | None = None,
    embedding_token_limit: int = DEFAULT_EMBEDDING_TOKEN_LIMIT,
    max_sentences: int | None = None,
    document_identity: str | None = None,
    document_title: str | None = None,
) -> list[dict[str, Any]]:
    """Pack adjacent sentences inside a section until the embedding budget.

    A sentence is the atomic provenance unit.  Packing does not cross section
    or table boundaries.  A sentence that exceeds the embedding budget is split
    independently; it is never combined with other sentences before splitting.
    """
    if token_counter is None:
        raise ValueError("an exact embedding token counter is required")
    counter = token_counter
    if embedding_token_limit <= 0:
        raise ValueError("embedding_token_limit must be positive")
    chunks: list[dict[str, Any]] = []
    group: list[Mapping[str, Any]] = []

    def emit(
        items: Sequence[Mapping[str, Any]],
        body: str,
        piece_index: int = 0,
        source_spans: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        if not items or not body.strip():
            return
        first = items[0]
        prefix = _context_prefix(document_title, first.get("heading_path") or [], counter) + "\n"
        available = embedding_token_limit - counter.count(prefix)
        if available <= 0:
            raise ValueError("embedding token budget is exhausted by structural context")
        text = f"{prefix}{body}" if prefix else body
        if not text.strip() or counter.count(text) > embedding_token_limit:
            raise ValueError("unable to produce a nonempty embedding input within the token budget")
        sentence_ids = [str(item.get("id")) for item in items]
        source_elements = sorted({str(value) for item in items for value in (item.get("source_element_ids") or [])})
        pages = sorted({int(page) for item in items for page in (item.get("pages") or []) if isinstance(page, int) and page > 0})
        spans = [
            dict(span)
            for span in (
                source_spans
                if source_spans is not None
                else [span for item in items for span in (item.get("source_spans") or [])]
            )
        ]
        table_row_ids = sorted({
            str(item.get("table_row_id"))
            for item in items
            if item.get("table_row_id")
        })
        table_cell_ids = sorted({
            str(cell_id)
            for item in items
            for cell_id in (item.get("table_cell_ids") or [])
            if cell_id
        })
        table_headers = sorted({
            str(item.get("table_headers"))
            for item in items
            if item.get("table_headers")
        })
        synthetic_span = any(item.get("alignment_precision") == "synthetic" for item in items)
        identity = table_row_ids or sentence_ids
        tags = sorted({str(tag) for item in items for tag in (item.get("tags") or [item.get("element_type") or item.get("label")]) if tag})
        tag_provenance: dict[str, str] = {}
        for item in items:
            provenance = item.get("tag_provenance")
            provenance = provenance if isinstance(provenance, Mapping) else {}
            for tag in (item.get("tags") or [item.get("element_type") or item.get("label")]):
                if tag:
                    tag_provenance.setdefault(str(tag), str(provenance.get(str(tag), "canonical_structure")))
        chunks.append({
            "chunk_id": stable_identity("chunk", document_identity or "document", identity, sentence_ids, piece_index),
            "chunk_order": len(chunks),
            "body_text": body,
            "contextualized_text": text,
            "sentence_ids": sentence_ids,
            "source_element_ids": source_elements,
            "source_spans": spans,
            "section_id": first.get("section_id"),
            "table_id": first.get("table_id"),
            "table_row_id": table_row_ids[0] if len(table_row_ids) == 1 else None,
            "table_row_ids": table_row_ids,
            "table_headers": table_headers,
            "table_cell_ids": table_cell_ids,
            "synthetic_span": synthetic_span,
            "alignment_precision": "synthetic" if synthetic_span else first.get("alignment_precision", "coarse"),
            "pages": pages,
            "heading_path": list(first.get("heading_path") or []),
            "tags": tags,
            "tag_provenance": tag_provenance,
            "token_count": counter.count(text),
        })

    def flush() -> None:
        nonlocal group
        if not group:
            return
        first = group[0]
        prefix = _context_prefix(document_title, first.get("heading_path") or [], counter) + "\n"
        available = embedding_token_limit - counter.count(prefix)
        if available <= 0:
            raise ValueError("embedding token budget is exhausted by structural context")
        body = _group_body(group)
        if counter.count(body) <= available:
            emit(group, body)
        else:
            # This path is only reachable for a single oversized sentence;
            # normal packing flushes before adding an overflowing sentence.
            if len(group) != 1:
                raise ValueError("chunk packer attempted to split multiple sentences")
            item = group[0]
            if item.get("table_row_id"):
                header = _table_header_line(item)
                row_label = str(item.get("table_row_prefix") or "")
                row_prefix = f"{header}\n{row_label}" if header else row_label
                row_body = str(item.get("table_row_body") or "").strip()
                row_available = available - counter.count(row_prefix)
                if not row_body or row_available <= 0:
                    raise ValueError("table row cannot fit with table headers and structural context")
                pieces = list(counter.split(row_body, row_available))
                bounded_row_pieces: list[str] = []
                for row_piece in pieces:
                    if counter.count(f"{prefix}{row_prefix}{row_piece}") <= embedding_token_limit:
                        bounded_row_pieces.append(row_piece)
                        continue
                    cursor = 0
                    while cursor < len(row_piece):
                        low, high = cursor + 1, len(row_piece)
                        best = cursor
                        while low <= high:
                            middle = (low + high) // 2
                            candidate = row_piece[cursor:middle]
                            if counter.count(f"{prefix}{row_prefix}{candidate}") <= embedding_token_limit:
                                best = middle
                                low = middle + 1
                            else:
                                high = middle - 1
                        if best == cursor:
                            raise ValueError("table row fragment cannot fit with table headers")
                        bounded_row_pieces.append(row_piece[cursor:best])
                        cursor = best
                for piece_index, row_piece in enumerate(bounded_row_pieces):
                    fragment = dict(item)
                    fragment["source_spans"] = []
                    fragment["alignment_precision"] = "synthetic"
                    emit(
                        [fragment],
                        f"{row_prefix}{row_piece}",
                        piece_index,
                        source_spans=[],
                    )
                group = []
                return
            splitter = counter.split_with_spans
            if splitter is not None:
                pieces = list(splitter(body, available))
            else:
                pieces = []
                cursor = 0
                for piece in counter.split(body, available):
                    start = body.find(piece, cursor)
                    if start < 0:
                        start = cursor
                    end = start + len(piece)
                    pieces.append((piece, start, end))
                    cursor = end
            bounded_pieces: list[tuple[str, int, int]] = []
            for piece, start, end in pieces:
                if counter.count(f"{prefix}{piece}") <= embedding_token_limit:
                    bounded_pieces.append((piece, start, end))
                    continue
                cursor = 0
                while cursor < len(piece):
                    low, high = cursor + 1, len(piece)
                    best = cursor
                    while low <= high:
                        middle = (low + high) // 2
                        if counter.count(f"{prefix}{piece[cursor:middle]}") <= embedding_token_limit:
                            best = middle
                            low = middle + 1
                        else:
                            high = middle - 1
                    if best == cursor:
                        raise ValueError("tokenizer cannot fit a fragment with its structural context")
                    bounded_pieces.append((piece[cursor:best], start + cursor, start + best))
                    cursor = best
            pieces = bounded_pieces
            for piece_index, (piece, start, end) in enumerate(pieces):
                original_spans = list(item.get("source_spans") or [])
                fragment_spans: list[dict[str, Any]] = []
                fragment_element_ids: set[str] = set()
                fragment_pages: set[int] = set()
                for span_value in original_spans:
                    span = dict(span_value)
                    span_start = int(span.get("start", 0))
                    span_end = int(span.get("end", span_start))
                    # ``start``/``end`` are sentence-relative, while the
                    # persisted source span is element-relative. Translate
                    # the fragment before intersecting with the source span.
                    overlap_start = max(span_start, span_start + start)
                    overlap_end = min(span_end, span_start + end)
                    if overlap_start >= overlap_end:
                        continue
                    span["start"] = overlap_start
                    span["end"] = overlap_end
                    fragment_spans.append(span)
                    if span.get("element_id"):
                        fragment_element_ids.add(str(span["element_id"]))
                for page in item.get("pages") or []:
                    if isinstance(page, int) and page > 0:
                        fragment_pages.add(page)
                fragment = dict(item)
                fragment["source_spans"] = fragment_spans
                fragment["source_element_ids"] = sorted(fragment_element_ids)
                fragment["pages"] = sorted(fragment_pages)
                emit([fragment], piece, piece_index, source_spans=fragment_spans)
        group = []

    previous_section: Any = object()
    previous_table: Any = object()
    previous_row: Any = object()

    def pack_limit_for(items: Sequence[Mapping[str, Any]]) -> int:
        if items and items[0].get("table_id"):
            return min(embedding_token_limit, TABLE_PACK_TOKEN_LIMIT)
        return embedding_token_limit

    for sentence in sentences:
        section = sentence.get("section_id")
        table = sentence.get("table_id")
        row_id = sentence.get("table_row_id")
        # Keep each table row as an independent retrieval unit.
        structural_change = section != previous_section or table != previous_table or (
            table and row_id != previous_row
        )
        sentence_ceiling = max_sentences is not None and len(group) >= max_sentences
        if group and (structural_change or sentence_ceiling):
            flush()
        if group:
            prefix = _context_prefix(document_title, group[0].get("heading_path") or [], counter) + "\n"
            candidate_items = [*group, sentence]
            candidate = _group_body(candidate_items)
            if counter.count(prefix) + counter.count(candidate) > pack_limit_for(candidate_items):
                flush()
        prefix = _context_prefix(document_title, sentence.get("heading_path") or [], counter) + "\n"
        singleton = _group_body([sentence])
        embedding_cost = counter.count(prefix) + counter.count(singleton)
        if not group and embedding_cost > embedding_token_limit:
            group.append(sentence)
            flush()
            previous_section, previous_table, previous_row = section, table, row_id
            continue
        if not group and embedding_cost > pack_limit_for([sentence]):
            group.append(sentence)
            flush()
            previous_section, previous_table, previous_row = section, table, row_id
            continue
        group.append(sentence)
        previous_section = section
        previous_table = table
        previous_row = row_id
    flush()
    return chunks


__all__ = [
    "CANONICAL_SCHEMA_VERSION",
    "CHUNK_MAX_SENTENCES",
    "DEFAULT_EMBEDDING_TOKEN_LIMIT",
    "TABLE_PACK_TOKEN_LIMIT",
    "EXTRACTION_PIPELINE_VERSION",
    "READING_EXCLUDED_LABELS",
    "RETRIEVAL_CHUNKING_VERSION",
    "RETRIEVAL_SOURCE_VERSION",
    "STRUCTURAL_CONTEXT_TOKEN_LIMIT",
    "TokenCounter",
    "build_canonical_payload",
    "derive_hierarchy",
    "pack_retrieval_chunks",
    "project_sentences",
    "reading_element_policy",
    "stable_fingerprint",
    "stable_identity",
    "stable_source_id",
    "SentencePipelineUnavailableError",
    "sentence_pipeline_identity",
]
