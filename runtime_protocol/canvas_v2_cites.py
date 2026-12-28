"""Citation id extraction for canvas v2 authoring (MDX/TSX)."""

from __future__ import annotations

import re

CITE_ID_PATTERN = re.compile(r"(?:src_[a-z0-9_]+|doc:[a-z0-9:._-]+|web:[a-z0-9:./_-]+)", re.IGNORECASE)

_CITE_VALUE = r"""(?:src_[^"']+|doc:[^"']+|web:[^"']+)"""

_CITE_EXTRACTORS = (
    re.compile(rf"""data-cite-id\s*=\s*["']({_CITE_VALUE})["']""", re.IGNORECASE),
    re.compile(rf"""<Cite\s+id\s*=\s*["']({_CITE_VALUE})["']""", re.IGNORECASE),
    re.compile(rf""""cite(?:Id)?"\s*:\s*"({_CITE_VALUE})""", re.IGNORECASE),
    re.compile(rf"\[({_CITE_VALUE})\]"),
    re.compile(rf"""\bid\s*=\s*["']({_CITE_VALUE})["']""", re.IGNORECASE),
)

NETWORK_EXEC_PATTERNS = (
    re.compile(r"\bfetch\s*\("),
    re.compile(r"\bXMLHttpRequest\b"),
    re.compile(r"\bWebSocket\b"),
    re.compile(r"\bEventSource\b"),
    re.compile(r"\bnavigator\.sendBeacon\s*\("),
    re.compile(r"\bimport\s*\("),
    re.compile(r"dangerouslySetInnerHTML"),
    re.compile(r"<script[\s>]", re.IGNORECASE),
    re.compile(r"javascript\s*:", re.IGNORECASE),
)

REMOTE_RESOURCE_PATTERNS = (
    re.compile(r"<img\b[^>]*\bsrc\s*=\s*['\"]https?://", re.IGNORECASE),
    re.compile(r"<iframe\b", re.IGNORECASE),
    re.compile(r"<object\b", re.IGNORECASE),
    re.compile(r"<embed\b", re.IGNORECASE),
    re.compile(r"<link\b[^>]*\bhref\s*=\s*['\"]https?://", re.IGNORECASE),
    re.compile(r"<audio\b[^>]*\bsrc\s*=\s*['\"]https?://", re.IGNORECASE),
    re.compile(r"<video\b[^>]*\bsrc\s*=\s*['\"]https?://", re.IGNORECASE),
    re.compile(r"<source\b[^>]*\bsrc\s*=\s*['\"]https?://", re.IGNORECASE),
    re.compile(r"url\s*\(\s*['\"]?https?://", re.IGNORECASE),
)

MDX_ALLOWED_COMPONENTS = frozenset(
    {
        "Cite",
        "Callout",
        "Table",
        "BarChart",
        "LineChart",
        "MetricCard",
        "MetricGrid",
        "Badge",
        "ResearchCanvas",
        "Tabs",
        "Tab",
        "Collapsible",
        "ComparisonView",
        "ComparisonColumn",
        "Mermaid",
        "MermaidFigure",
        "MathBlock",
        "Math",
        "WebLink",
    }
)

TSX_ALLOWED_IMPORTS = frozenset(
    {"react", "./askpdf-canvas-kit.tsx", "./askpdf-kit", "askpdf/canvas-kit", "@askpdf/kit"}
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
    body = text or ""
    for pattern in NETWORK_EXEC_PATTERNS:
        hit = pattern.search(body)
        if hit:
            return hit.group(0)
    for pattern in REMOTE_RESOURCE_PATTERNS:
        hit = pattern.search(body)
        if hit:
            return hit.group(0)
    return None