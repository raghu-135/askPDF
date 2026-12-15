"""Page-range helpers for read_context (detection, coverage gaps)."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

MAX_READ_CONTEXT_PAGES_SPAN = 50

_PAGE_RANGE_RE = re.compile(
    r"(?:(?:pages?|pp\.?)\s*)"
    r"(\d+)\s*(?:-|–|—|to|through)\s*(\d+)"
    r"|"
    r"(?:pages?|pp\.?)\s*((?:\d+\s*(?:,|and)\s*)+\d+|\d+)",
    re.IGNORECASE,
)


def normalise_page_numbers(values: Iterable[Any]) -> list[int]:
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
            pages.update(range(first, min(last, first + MAX_READ_CONTEXT_PAGES_SPAN - 1) + 1))
        if not re.search(r"\d+\s*(?:-|–|to)\s*\d+", text):
            pages.update(int(part) for part in re.findall(r"\d+", text) if int(part) > 0)
    return sorted(pages)


def parse_pages_spec(value: Any) -> list[int]:
    """Parse pages field: inclusive range string, comma list, or integers."""

    if value is None:
        return []
    if isinstance(value, int):
        return normalise_page_numbers([value])
    if isinstance(value, list):
        return normalise_page_numbers(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return []
        return normalise_page_numbers([stripped.replace(" and ", ",")])
    raise ValueError("pages must be a page range string, integer, or list of page numbers")


def extract_page_ranges(text: str) -> list[tuple[int, int]]:
    """Return inclusive (start, end) ranges mentioned in free text."""

    ranges: list[tuple[int, int]] = []
    for match in _PAGE_RANGE_RE.finditer(str(text or "")):
        if match.group(1) and match.group(2):
            start, end = sorted((int(match.group(1)), int(match.group(2))))
            ranges.append((start, min(end, start + MAX_READ_CONTEXT_PAGES_SPAN - 1)))
            continue
        list_part = match.group(3)
        if not list_part:
            continue
        pages = normalise_page_numbers([list_part.replace(" and ", ",")])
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


def page_coverage_gap_lines(coverage: Mapping[str, Any]) -> list[str]:
    if not isinstance(coverage, Mapping):
        return []
    document_id = str(coverage.get("document_id") or "document")
    missing = [
        int(value)
        for value in coverage.get("pages_missing") or []
        if str(value).isdigit() or isinstance(value, int)
    ]
    partial = [
        int(value)
        for value in coverage.get("pages_partial") or []
        if str(value).isdigit() or isinstance(value, int)
    ]
    lines: list[str] = []
    if missing:
        pages = ", ".join(str(page) for page in sorted(set(missing)))
        lines.append(f"page_read_gap: Could not read {document_id} page(s) {pages} (no indexed text).")
    if partial:
        pages = ", ".join(str(page) for page in sorted(set(partial)))
        lines.append(
            f"page_read_partial: {document_id} page(s) {pages} were truncated; "
            "continue with read_context pages mode and the continuation cursor."
        )
    return lines