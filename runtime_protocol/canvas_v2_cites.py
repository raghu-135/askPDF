"""Citation id extraction for canvas v2 authoring (MDX/TSX)."""

from __future__ import annotations

import re

CITE_ID_PATTERN = re.compile(r"src_[a-z0-9_]+", re.IGNORECASE)

_CITE_EXTRACTORS = (
    re.compile(r"""data-cite-id\s*=\s*["'](src_[^"']+)["']""", re.IGNORECASE),
    re.compile(r"""<Cite\s+id\s*=\s*["'](src_[^"']+)["']""", re.IGNORECASE),
    re.compile(r""""cite(?:Id)?"\s*:\s*"(src_[^"]+)""", re.IGNORECASE),
    re.compile(r"\[(src_[^\]]+)\]"),
    re.compile(r"""\bid\s*=\s*["'](src_[^"']+)["']""", re.IGNORECASE),
)

FORBIDDEN_CANVAS_PATTERNS = (
    re.compile(r"\bfetch\s*\("),
    re.compile(r"\bXMLHttpRequest\b"),
    re.compile(r"\bimport\s*\("),
    re.compile(r"https?://", re.IGNORECASE),
    re.compile(r"dangerouslySetInnerHTML"),
    re.compile(r"<script[\s>]", re.IGNORECASE),
)

MDX_ALLOWED_COMPONENTS = frozenset(
    {
        "Cite",
        "Callout",
        "Table",
        "BarChart",
        "ResearchCanvas",
        "Tabs",
        "Tab",
        "Collapsible",
        "ComparisonView",
        "ComparisonColumn",
    }
)

TSX_ALLOWED_IMPORTS = frozenset(
    {"react", "./askpdf-canvas-kit.tsx", "./askpdf-kit", "askpdf/canvas-kit"}
)

MIN_CANVAS_SOURCE_CHARS = 80


def extract_citation_ids(text: str) -> list[str]:
    found: set[str] = set()
    body = str(text or "")
    for pattern in _CITE_EXTRACTORS:
        for match in pattern.finditer(body):
            found.add(match.group(1).lower())
    for match in CITE_ID_PATTERN.finditer(body):
        found.add(match.group(0).lower())
    return sorted(found)


def forbidden_canvas_pattern(text: str) -> str | None:
    for pattern in FORBIDDEN_CANVAS_PATTERNS:
        hit = pattern.search(text or "")
        if hit:
            return hit.group(0)
    return None