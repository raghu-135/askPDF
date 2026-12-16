from __future__ import annotations

import re
from dataclasses import dataclass

from runtime_protocol.canvas_v2_cites import (
    FORBIDDEN_CANVAS_PATTERNS,
    MDX_ALLOWED_COMPONENTS,
    MIN_CANVAS_SOURCE_CHARS,
    TSX_ALLOWED_IMPORTS,
    extract_citation_ids,
    forbidden_canvas_pattern,
)

_TSX_IMPORT_RE = re.compile(r"""import\s+[^;]+from\s+['"]([^'"]+)['"]""", re.MULTILINE)
_MDX_COMPONENT_RE = re.compile(r"<([A-Z][A-Za-z0-9]*)\b")


@dataclass(frozen=True)
class CanvasValidationResult:
    ok: bool
    errors: list[str]
    warnings: list[str]
    cite_ids: list[str]


def validate_canvas_source(
    *,
    format: str,
    source: str,
    allowed_cite_ids: set[str],
) -> CanvasValidationResult:
    errors: list[str] = []
    warnings: list[str] = []
    text = str(source or "").strip()
    forbid = forbidden_canvas_pattern(text)
    if forbid:
        errors.append(f"forbidden pattern: {forbid}")

    normalized_allowed = {str(item).strip().lower() for item in allowed_cite_ids if str(item).strip()}
    cite_ids = extract_citation_ids(text)
    unknown = [cid for cid in cite_ids if cid not in normalized_allowed]
    if unknown:
        errors.append(f"unknown cite ids: {', '.join(unknown)}")
    if not cite_ids:
        warnings.append("no citations detected")
    if len(text) < MIN_CANVAS_SOURCE_CHARS:
        errors.append("canvas too short or empty")

    if format == "mdx":
        if re.search(r"^import\s", text, re.MULTILINE):
            errors.append("MDX forbids import statements")
        for match in _MDX_COMPONENT_RE.finditer(text):
            name = match.group(1)
            if name not in MDX_ALLOWED_COMPONENTS:
                errors.append(f"component not allowed: {name}")
        if not re.search(r"#\s+", text):
            warnings.append("no markdown heading")
    elif format == "tsx":
        for match in _TSX_IMPORT_RE.finditer(text):
            spec = match.group(1)
            if spec not in TSX_ALLOWED_IMPORTS and not spec.startswith("@askpdf/kit"):
                errors.append(f"import not allowlisted: {spec}")
        if not re.search(r"export\s+default", text):
            errors.append("missing default export component")
    else:
        errors.append(f"unsupported canvas format: {format}")

    return CanvasValidationResult(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        cite_ids=cite_ids,
    )


def tsx_to_mdx_fallback(source: str, *, title: str) -> str:
    """Structural fallback when TSX validation fails."""

    body = str(source or "").strip()
    if not body:
        return f"# {title}\n\n(Canvas could not be rendered as TSX.)"
    return f"# {title}\n\n<Callout tone=\"warning\">This canvas was recovered from TSX after validation failed.</Callout>\n\n```\n{body[:4000]}\n```\n"