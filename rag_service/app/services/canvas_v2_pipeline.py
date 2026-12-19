from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping

from app.models.canvas_v2 import CanvasAuthoringFormat, CanvasSpecV2
from app.services.canvas_v2_citations import normalize_citation_catalog, resolve_canvas_citations
from app.services.canvas_v2_compile import compile_canvas_iframe_script
from app.services.canvas_v2_text import normalize_canvas_title
from app.services.canvas_v2_validator import CanvasValidationResult, validate_canvas_source

RepairFn = Callable[..., Awaitable[str | None]]
MdxFallbackFn = Callable[..., Awaitable[str | None]]


@dataclass(frozen=True)
class CanvasPipelineResult:
    spec: CanvasSpecV2 | None
    validation: CanvasValidationResult | None
    error_code: str | None = None
    error_message: str | None = None
    repaired: bool = False
    fallback_format: CanvasAuthoringFormat | None = None


async def compile_canvas_v2_source(
    *,
    title: str,
    format: CanvasAuthoringFormat,
    source: str,
    allowed_cite_ids: set[str],
    citation_catalog: Mapping[str, Any] | None,
    repair_fn: RepairFn | None = None,
    mdx_fallback_fn: MdxFallbackFn | None = None,
) -> CanvasPipelineResult:
    title = normalize_canvas_title(title)
    catalog = normalize_citation_catalog(citation_catalog)
    merged_allowed = set(allowed_cite_ids) | set(catalog.keys())

    async def attempt(fmt: CanvasAuthoringFormat, body: str, *, repaired: bool = False) -> CanvasPipelineResult:
        validation = validate_canvas_source(format=fmt, source=body, allowed_cite_ids=merged_allowed)
        if not validation.ok:
            return CanvasPipelineResult(spec=None, validation=validation, repaired=repaired)
        try:
            citations = resolve_canvas_citations(validation.cite_ids, catalog)
        except ValueError as exc:
            validation.errors.append(str(exc))
            return CanvasPipelineResult(
                spec=None,
                validation=validation,
                error_code="canvas_cite_unresolved",
                error_message=str(exc),
                repaired=repaired,
            )
        compiled = compile_canvas_iframe_script(format=fmt, source=body)
        if not compiled.ok or not compiled.compiled_script:
            compile_err = compiled.error or "canvas compile failed"
            validation.errors.append(compile_err)
            return CanvasPipelineResult(
                spec=None,
                validation=validation,
                error_code="invalid_canvas",
                error_message=compile_err,
                repaired=repaired,
            )
        spec = CanvasSpecV2(
            format=fmt,
            title=title.strip(),
            source=body,
            compiled_script=compiled.compiled_script,
            citations=citations,
        )
        return CanvasPipelineResult(spec=spec, validation=validation, repaired=repaired)

    validation = validate_canvas_source(format=format, source=source, allowed_cite_ids=merged_allowed)
    if validation.ok:
        return await attempt(format, source)

    last_validation = validation
    if repair_fn is not None:
        repaired_source = await repair_fn(format=format, source=source, errors=validation.errors)
        if repaired_source:
            result = await attempt(format, repaired_source, repaired=True)
            if result.spec is not None:
                return result
            if result.validation is not None:
                last_validation = result.validation

    if format == "tsx" and mdx_fallback_fn is not None:
        mdx_body = await mdx_fallback_fn(
            title=title,
            tsx_source=source,
            errors=last_validation.errors if last_validation else validation.errors,
        )
        if mdx_body:
            mdx_result = await attempt("mdx", mdx_body)
            if mdx_result.spec is not None:
                return CanvasPipelineResult(
                    spec=mdx_result.spec,
                    validation=mdx_result.validation,
                    repaired=mdx_result.repaired,
                    fallback_format="mdx",
                )
            if mdx_result.validation is not None:
                last_validation = mdx_result.validation

    errors = last_validation.errors if last_validation else validation.errors
    return CanvasPipelineResult(
        spec=None,
        validation=last_validation,
        error_code="invalid_canvas",
        error_message="; ".join(errors) if errors else "canvas validation failed",
    )


def apply_str_replace(source: str, *, old: str, new: str) -> str:
    if old not in source:
        raise ValueError("str_replace old_string not found")
    if source.count(old) != 1:
        raise ValueError("str_replace old_string must match exactly once")
    return source.replace(old, new, 1)