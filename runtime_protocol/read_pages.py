"""Shared read_pages tool contract helpers (cursor, page detection, coverage gaps)."""

from __future__ import annotations

import base64
import json
import re
from typing import Any, Iterable, Mapping

READ_PAGES_TOOL_NAME = "read_pages"
READ_PAGES_CURSOR_KIND = "read_pages"
READ_PAGES_CURSOR_VERSION = 1
DEFAULT_READ_PAGES_CHAR_BUDGET = 24_000
MAX_READ_PAGES_CHAR_BUDGET = 48_000
MAX_READ_PAGES_SPAN = 50

_PAGE_RANGE_RE = re.compile(
    r"(?:(?:pages?|pp\.?)\s*)"
    r"(\d+)\s*(?:-|–|—|to|through)\s*(\d+)"
    r"|"
    r"(?:pages?|pp\.?)\s*((?:\d+\s*(?:,|and)\s*)+\d+|\d+)",
    re.IGNORECASE,
)


def _normalise_pages(values: Iterable[Any]) -> list[int]:
    pages: set[int] = set()
    for item in values:
        if isinstance(item, int) and item > 0:
            pages.add(item)
            continue
        if isinstance(item, str) and item.strip().isdigit():
            pages.add(int(item.strip()))
            continue
        text = str(item or "")
        for start, end in re.findall(r"(\d+)\s*(?:-|–|to)\s*(\d+)", text, re.IGNORECASE):
            first, last = sorted((int(start), int(end)))
            pages.update(range(first, min(last, first + MAX_READ_PAGES_SPAN - 1) + 1))
        if not re.search(r"\d+\s*(?:-|–|to)\s*\d+", text):
            pages.update(int(part) for part in re.findall(r"\d+", text) if int(part) > 0)
    return sorted(pages)


def extract_page_ranges(text: str) -> list[tuple[int, int]]:
    """Return inclusive (start, end) ranges mentioned in free text."""

    ranges: list[tuple[int, int]] = []
    for match in _PAGE_RANGE_RE.finditer(str(text or "")):
        if match.group(1) and match.group(2):
            start, end = sorted((int(match.group(1)), int(match.group(2))))
            ranges.append((start, min(end, start + MAX_READ_PAGES_SPAN - 1)))
            continue
        list_part = match.group(3)
        if not list_part:
            continue
        pages = _normalise_pages([list_part.replace(" and ", ",")])
        if len(pages) == 1:
            ranges.append((pages[0], pages[0]))
        elif pages:
            ranges.append((pages[0], pages[-1]))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            prev_start, prev_end = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def expand_page_range(page_start: int, page_end: int) -> list[int]:
    start, end = sorted((int(page_start), int(page_end)))
    if start <= 0:
        raise ValueError("page numbers must be positive")
    if end - start + 1 > MAX_READ_PAGES_SPAN:
        raise ValueError(f"page range may span at most {MAX_READ_PAGES_SPAN} pages")
    return list(range(start, end + 1))


def encode_read_pages_cursor(
    *,
    manifest_id: str,
    document_id: str,
    source_version: str,
    page_list: list[int],
    start_page_index: int,
    char_offset: int,
    char_budget: int,
) -> str:
    payload = {
        "version": READ_PAGES_CURSOR_VERSION,
        "kind": READ_PAGES_CURSOR_KIND,
        "manifest_id": manifest_id,
        "document_id": document_id,
        "source_version": source_version,
        "pages": list(page_list),
        "page_index": max(0, int(start_page_index)),
        "char_offset": max(0, int(char_offset)),
        "char_budget": int(char_budget),
    }
    return base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()


def decode_read_pages_cursor(value: str | None) -> dict[str, Any]:
    if not value:
        return {"page_index": 0, "char_offset": 0}
    try:
        decoded = json.loads(base64.urlsafe_b64decode(value.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise ValueError("invalid read_pages continuation cursor") from exc
    if not isinstance(decoded, dict) or decoded.get("kind") != READ_PAGES_CURSOR_KIND:
        raise ValueError("invalid read_pages continuation cursor")
    decoded["page_index"] = max(0, int(decoded.get("page_index", 0)))
    decoded["char_offset"] = max(0, int(decoded.get("char_offset", 0)))
    return decoded


def page_coverage_gap_lines(coverage: Mapping[str, Any]) -> list[str]:
    if not isinstance(coverage, Mapping):
        return []
    document_id = str(coverage.get("document_id") or "document")
    missing = [int(value) for value in coverage.get("pages_missing") or [] if str(value).isdigit() or isinstance(value, int)]
    partial = [int(value) for value in coverage.get("pages_partial") or [] if str(value).isdigit() or isinstance(value, int)]
    lines: list[str] = []
    if missing:
        pages = ", ".join(str(page) for page in sorted(set(missing)))
        lines.append(f"page_read_gap: Could not read {document_id} page(s) {pages} (no indexed text).")
    if partial:
        pages = ", ".join(str(page) for page in sorted(set(partial)))
        lines.append(f"page_read_partial: {document_id} page(s) {pages} were truncated; continue with read_pages cursor.")
    return lines