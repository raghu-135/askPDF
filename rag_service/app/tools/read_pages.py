"""Full page-range reads for Deep Research (bounded with explicit continuation)."""

from __future__ import annotations

from typing import Any

from app.agent.tool_contract import ToolWarningCode, make_tool_error_result, make_tool_result, tool_started
from app.db import get_file_parsed_sentences
from app.db.repositories.canonical_document_repo import get_canonical_document_repo
from app.tools.context import ToolInvocationContext
from app.tools.contracts import ReadPagesRequest
from app.tools.retrieval_knowledge import (
    _scoped_files,
    _schedule_document_repair,
    _source_from_chunk,
)
from app.tools.services import DefaultToolServices, get_tool_services
from app.services.document_projection_service import evaluate_retrieval_readiness
from runtime_protocol.read_pages import (
    DEFAULT_READ_PAGES_CHAR_BUDGET,
    READ_PAGES_TOOL_NAME,
    decode_read_pages_cursor,
    encode_read_pages_cursor,
    expand_page_range,
    page_coverage_gap_lines,
)


def _chunk_page_numbers(chunk: Any) -> list[int]:
    start = int(getattr(chunk, "page_start", 0) or 0)
    end = int(getattr(chunk, "page_end", 0) or start or 0)
    if start <= 0:
        return []
    if end < start:
        end = start
    return list(range(start, min(end, start + 999) + 1))


def _printed_page_labels(file_hash: str, pages: list[int], parsed: dict[str, Any] | None) -> dict[int, str]:
    labels: dict[int, str] = {}
    sentences = (parsed or {}).get("sentences") if isinstance(parsed, dict) else None
    if not isinstance(sentences, list):
        return labels
    for item in sentences:
        if not isinstance(item, dict):
            continue
        page = item.get("page") or item.get("page_number")
        try:
            page_no = int(page)
        except (TypeError, ValueError):
            continue
        if page_no not in pages:
            continue
        printed = item.get("printed_page") or item.get("printed_page_label") or item.get("page_label")
        if printed is not None and str(printed).strip():
            labels.setdefault(page_no, str(printed).strip())
    return labels


def _assemble_page_text(chunks: list[Any], page: int) -> str:
    parts: list[str] = []
    for chunk in chunks:
        if page not in _chunk_page_numbers(chunk):
            continue
        body = str(getattr(chunk, "body_text", "") or "").strip()
        if body:
            parts.append(body)
    return "\n\n".join(parts)


async def read_pages(
    request: ReadPagesRequest,
    context: ToolInvocationContext,
    *,
    services: DefaultToolServices | None = None,
):
    started = tool_started()
    tool_name = READ_PAGES_TOOL_NAME
    services = services or get_tool_services()
    try:
        if not context.thread_id or not context.embedding_model:
            return make_tool_result(
                tool_name=tool_name,
                content="No thread context found.",
                context=context,
                started=started,
                warnings=[ToolWarningCode.MISSING_THREAD_CONTEXT],
            )
        try:
            lookup, file_hashes = await _scoped_files(
                context,
                requested=request.document_id,
                services=services,
            )
        except PermissionError as exc:
            return make_tool_error_result(
                tool_name=tool_name,
                error=exc,
                context=context,
                started=started,
                user_message="This document is not available in the current thread scope.",
                code="document_scope_forbidden",
                evidence_gap=True,
            )
        readiness = await evaluate_retrieval_readiness(
            request.document_id,
            context.embedding_model,
            thread_id=context.thread_id,
        )
        manifest = readiness.get("manifest")
        if not readiness.get("ready") or manifest is None:
            await _schedule_document_repair(
                file_hash=request.document_id,
                embedding_model=context.embedding_model,
                thread_id=context.thread_id,
                readiness=readiness,
            )
            return make_tool_result(
                tool_name=tool_name,
                content="Document index is not ready for full page reads.",
                context=context,
                started=started,
                warnings=[ToolWarningCode.MISSING_DOCUMENT_VECTORS, ToolWarningCode.INDEXING_IN_PROGRESS],
                artifacts={"readiness": "repair_in_progress"},
            )
        repo = get_canonical_document_repo()
        canonical = await repo.get(request.document_id)
        if canonical is None or canonical.status != "completed":
            return make_tool_result(
                tool_name=tool_name,
                content="The document is not ready for page reads.",
                context=context,
                started=started,
                warnings=[ToolWarningCode.MISSING_DOCUMENT_VECTORS],
            )
        requested_pages = expand_page_range(request.page_start, request.page_end)
        char_budget = min(int(request.char_budget or DEFAULT_READ_PAGES_CHAR_BUDGET), 48_000)
        chunks = await repo.get_chunks(
            request.document_id,
            context.embedding_model,
            manifest_id=str(manifest.manifest_id),
        )
        chunks = sorted(chunks, key=lambda item: int(item.chunk_order or 0))
        parsed = await get_file_parsed_sentences(request.document_id)
        printed = _printed_page_labels(request.document_id, requested_pages, parsed)
        page_bodies: dict[int, str] = {}
        pages_with_text: list[int] = []
        for page in requested_pages:
            text = _assemble_page_text(chunks, page)
            if text.strip():
                pages_with_text.append(page)
                label = printed.get(page)
                header = f"--- Page {page}" + (f" (printed {label})" if label else "") + " ---"
                page_bodies[page] = f"{header}\n{text.strip()}"
        pages_missing = [page for page in requested_pages if page not in pages_with_text]

        cursor_payload = decode_read_pages_cursor(request.cursor)
        source_version = str(getattr(manifest, "source_version", "") or "")
        if request.cursor:
            if (
                str(cursor_payload.get("manifest_id")) != str(manifest.manifest_id)
                or str(cursor_payload.get("document_id")) != request.document_id
                or str(cursor_payload.get("source_version")) != source_version
                or list(cursor_payload.get("pages") or []) != requested_pages
                or int(cursor_payload.get("char_budget", -1)) != char_budget
            ):
                raise ValueError("read_pages continuation cursor does not match this request")

        ordered_pages = [page for page in requested_pages if page in page_bodies]
        ordered_sections = [page_bodies[page] for page in ordered_pages]
        section_offsets: list[tuple[int, int, int]] = []
        cursor = 0
        for page_no, section in zip(ordered_pages, ordered_sections):
            start = cursor
            cursor += len(section)
            section_offsets.append((page_no, start, cursor))
            cursor += 2  # join gap between pages
        full_text = "\n\n".join(ordered_sections)
        start_offset = int(cursor_payload.get("char_offset", 0)) if request.cursor else 0
        slice_text = full_text[start_offset : start_offset + char_budget]
        next_global_offset = start_offset + len(slice_text)
        truncated = next_global_offset < len(full_text)

        pages_partial: list[int] = []
        if truncated:
            for page_no, start, end in section_offsets:
                if end <= start_offset:
                    continue
                if start >= next_global_offset:
                    pages_partial.append(page_no)
                elif start_offset <= start < next_global_offset < end:
                    pages_partial.append(page_no)

        next_cursor = None
        if truncated:
            next_cursor = encode_read_pages_cursor(
                manifest_id=str(manifest.manifest_id),
                document_id=request.document_id,
                source_version=source_version,
                page_list=requested_pages,
                start_page_index=0,
                char_offset=next_global_offset,
                char_budget=char_budget,
            )

        coverage = {
            "document_id": request.document_id,
            "requested_pages": requested_pages,
            "pages_with_text": pages_with_text,
            "pages_missing": pages_missing,
            "pages_partial": sorted(set(pages_partial)),
            "printed_page_labels": printed,
        }
        sources = []
        for chunk in chunks:
            if not _chunk_page_numbers(chunk):
                continue
            if not any(page in requested_pages for page in _chunk_page_numbers(chunk)):
                continue
            sources.append(
                _source_from_chunk(
                    chunk,
                    generation=canonical.generation,
                    manifest_id=str(manifest.manifest_id),
                    extraction_fingerprint=canonical.extraction_fingerprint,
                    chunking_fingerprint=str(getattr(manifest, "chunking_fingerprint", "") or ""),
                    document_lookup=lookup,
                )
            )
        content = slice_text
        if truncated and next_cursor:
            content += (
                f"\n\n[Response truncated at {char_budget} characters. "
                f"Call read_pages again with the same document_id, page_start, page_end, "
                f"and cursor={next_cursor!r} to continue.]"
            )

        artifacts = {
            "page_coverage": coverage,
            "continuation": next_cursor,
            "truncated": truncated,
            "char_count": len(slice_text),
            "readiness": "ready",
        }
        warnings = []
        if truncated:
            warnings.append(ToolWarningCode.RESPONSE_TRUNCATED)
        gap_lines = page_coverage_gap_lines(coverage)
        if gap_lines:
            artifacts["coverage_gaps"] = gap_lines

        return make_tool_result(
            tool_name=tool_name,
            content=content or "No text was indexed for the requested page range.",
            context=context,
            started=started,
            sources=sources[:200],
            artifacts=artifacts,
            warnings=warnings,
        )
    except PermissionError as exc:
        return make_tool_error_result(
            tool_name=tool_name,
            error=exc,
            context=context,
            started=started,
            user_message=str(exc),
            code="document_scope_forbidden",
            evidence_gap=True,
        )
    except Exception as exc:
        return make_tool_error_result(
            tool_name=tool_name,
            error=exc,
            context=context,
            started=started,
            user_message=f"Error reading document pages: {exc}",
        )


__all__ = ["read_pages"]