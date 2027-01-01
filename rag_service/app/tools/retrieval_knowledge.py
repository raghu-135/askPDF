"""Hierarchical document retrieval tools over canonical projections."""

from __future__ import annotations

import base64
import json
import logging
import re
from collections import defaultdict
from dataclasses import replace
from typing import Any, Literal, Mapping

from runtime_protocol.evidence_contract import evidence_segment
from app.agent.tool_contract import ToolWarningCode, make_tool_error_result, make_tool_result, tool_started
from app.db.repositories.canonical_document_repo import get_canonical_document_repo
from app.rag.retrieval import (
    _combine_group_bodies,
    expand_synthetic_sentence_siblings,
    format_search_knowledge_content,
    reassemble_document_chunks_by_reading_order,
)
from app.tools.contracts import InspectDocumentRequest, ReadContextRequest, SearchKnowledgeRequest
from app.tools.context import ToolInvocationContext
from app.tools.document_scope import scoped_files as _scoped_files
from app.tools.services import DefaultToolServices, get_tool_services
from app.services.embedding_model_service import EmbeddingModelResolutionError, resolve_thread_embedding_context
from app.services.embedding_tokenizer import EmbeddingTokenizerUnavailableError, resolve_embedding_tokenizer
from runtime_protocol.read_context_pages import (
    chunk_page_numbers,
    dedupe_chunks_by_id,
    printed_page_labels,
)

from runtime_protocol.tool_contract import ToolErrorCode, ToolResult, validate_tool_result_payload

logger = logging.getLogger(__name__)


def _read_context_continuation_notice(
    *,
    token_budget: int,
    next_cursor: str,
    read_mode: Literal["pages", "source"],
) -> str:
    if read_mode == "pages":
        return (
            f"\n\n[Response truncated at {token_budget} tokens. "
            f"Call read_context again with the same document_id, pages, "
            f"and cursor={next_cursor!r} to continue.]"
        )
    return (
        f"\n\n[Response truncated at {token_budget} tokens or transport limits. "
        f"Call read_context again with the same source_id, expansion, "
        f"and cursor={next_cursor!r} to continue.]"
    )


def _pages_partial_after_segment(
    *,
    pages_with_text: list[int],
    overlapping: list[Any],
    requested_pages: list[int],
    offset: int,
    pages_included: set[int],
    pages_touched: set[int],
    seen_chunk_ids: set[str],
    chunk: Any | None,
    page_no: int | None,
    truncated: bool,
) -> list[int]:
    if not truncated:
        return []
    included_ids = set(seen_chunk_ids)
    touched = set(pages_touched)
    included_pages = set(pages_included)
    if chunk is not None:
        chunk_id = str(chunk.chunk_id or "")
        if chunk_id:
            included_ids.add(chunk_id)
    if page_no is not None:
        touched.add(page_no)
        included_pages.add(page_no)
    pages_partial: list[int] = []
    for page in pages_with_text:
        page_chunks = [item for item in overlapping if page in chunk_page_numbers(item)]
        included = {str(item.chunk_id) for item in page_chunks if str(item.chunk_id) in included_ids}
        if page in touched and len(included) < len({str(item.chunk_id) for item in page_chunks}):
            pages_partial.append(page)
        elif page not in included_pages and page in requested_pages[offset:]:
            pages_partial.append(page)
    return sorted(set(pages_partial))


def _read_context_transport_fits(
    *,
    content: str,
    sources: list[dict[str, Any]],
    warnings: list[str],
    artifacts: dict[str, Any],
    tool_name: str,
    context: ToolInvocationContext,
    started: float,
    token_budget: int,
    read_mode: Literal["pages", "source"],
    next_cursor: str | None,
) -> bool:
    body = str(content or "")
    final_artifacts = dict(artifacts)
    final_warnings = list(warnings)
    if next_cursor:
        final_artifacts["continuation"] = next_cursor
        final_artifacts["truncated"] = True
        if ToolWarningCode.RESPONSE_TRUNCATED.value not in final_warnings:
            final_warnings.append(ToolWarningCode.RESPONSE_TRUNCATED.value)
        body += _read_context_continuation_notice(
            token_budget=token_budget,
            next_cursor=next_cursor,
            read_mode=read_mode,
        )
    preview = make_tool_result(
        tool_name=tool_name,
        content=body,
        context=context,
        started=started,
        sources=sources[:200],
        artifacts=final_artifacts,
        warnings=final_warnings,
    )
    try:
        validate_tool_result_payload(preview.model_dump(mode="json", exclude_none=False))
        return True
    except ValueError:
        return False


async def _with_thread_embedding(context: ToolInvocationContext) -> ToolInvocationContext | None:
    if not context.thread_id:
        return None
    if context.embedding_model:
        return context
    try:
        thread_ctx = await resolve_thread_embedding_context(context.thread_id)
    except EmbeddingModelResolutionError:
        return None
    return replace(context, embedding_model=thread_ctx.embedding_model)


def _cursor_offset(value: str | None) -> int:
    if not value:
        return 0
    try:
        decoded = json.loads(base64.urlsafe_b64decode(value.encode("ascii")).decode("utf-8"))
        return max(0, int(decoded.get("offset", 0)))
    except Exception:
        raise ValueError("invalid continuation cursor")


def _cursor(offset: int) -> str:
    return base64.urlsafe_b64encode(json.dumps({"offset": max(0, offset)}, separators=(",", ":")).encode()).decode()


def _context_cursor(
    *,
    manifest_id: str,
    generation: str,
    source_version: str,
    token_budget: int,
    tokenizer_fingerprint: str,
    segment_index: int,
    read_mode: str = "source",
    anchor_chunk_id: str | None = None,
    expansion: str | None = None,
    document_id: str | None = None,
    pages: list[int] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "version": 2,
        "kind": "read_context",
        "read_mode": read_mode,
        "manifest_id": manifest_id,
        "generation": generation,
        "source_version": source_version,
        "token_budget": int(token_budget),
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "segment_index": max(0, int(segment_index)),
    }
    if read_mode == "pages":
        payload["document_id"] = str(document_id or "")
        payload["pages"] = list(pages or [])
    else:
        payload["anchor_chunk_id"] = str(anchor_chunk_id or "")
        payload["expansion"] = str(expansion or "chunk")
    return base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()


def _context_cursor_payload(value: str | None) -> dict[str, Any]:
    if not value:
        return {"segment_index": 0}
    try:
        decoded = json.loads(base64.urlsafe_b64decode(value.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise ValueError("invalid context continuation cursor") from exc
    if not isinstance(decoded, dict) or decoded.get("kind") != "read_context" or decoded.get("version") != 2:
        raise ValueError("invalid context continuation cursor")
    decoded["segment_index"] = max(0, int(decoded.get("segment_index", 0)))
    if "read_mode" not in decoded:
        decoded["read_mode"] = "source"
    return decoded


def _normalise_pages(value: Any) -> list[int]:
    values = [value] if isinstance(value, str) else list(value or []) if isinstance(value, (list, tuple, set)) else []
    pages: set[int] = set()
    for item in values:
        if isinstance(item, int) or (isinstance(item, str) and item.strip().isdigit()):
            page = int(item)
            if page > 0:
                pages.add(page)
            continue
        for start, end in re.findall(r"(\d+)\s*(?:-|–|to)\s*(\d+)", str(item), re.IGNORECASE):
            first, last = sorted((int(start), int(end)))
            pages.update(range(first, min(last, first + 999) + 1))
        if not re.search(r"\d+\s*(?:-|–|to)\s*\d+", str(item)):
            pages.update(int(part) for part in re.findall(r"\d+", str(item)) if int(part) > 0)
    return sorted(pages)


def _thread_file_name(file_hash: Any, document_lookup: Mapping[str, Any] | None) -> str | None:
    if not file_hash or not document_lookup:
        return None
    raw = document_lookup.get(str(file_hash))
    if isinstance(raw, dict):
        name = str(raw.get("file_name") or raw.get("title") or "").strip()
        return name or None
    if isinstance(raw, str):
        return str(raw).strip() or None
    return None


def _source_from_chunk(
    chunk: Any,
    *,
    score: Any = None,
    role: str = "evidence",
    generation: str | None = None,
    manifest_id: str | None = None,
    extraction_fingerprint: str | None = None,
    chunking_fingerprint: str | None = None,
    document_lookup: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = dict(getattr(chunk, "metadata_json", None) or {}) if not isinstance(chunk, dict) else dict(chunk.get("metadata") or {})
    get = chunk.get if isinstance(chunk, dict) else lambda key, default=None: getattr(chunk, key, default)
    pages = _normalise_pages(metadata.get("pages") or get("pages", []))
    chunk_id = str(get("chunk_id", "") or "")
    source_id = str(get("source_id", "") or "")
    if not source_id:
        raise ValueError("chunk source identity is missing")
    generation = str(
        generation or get("generation", "") or metadata.get("generation") or ""
    )
    manifest_id = str(
        manifest_id or get("manifest_id", "") or metadata.get("manifest_id") or ""
    )
    extraction_fingerprint = str(
        extraction_fingerprint
        or get("extraction_fingerprint", "")
        or metadata.get("extraction_fingerprint")
        or ""
    )
    chunking_fingerprint = str(
        chunking_fingerprint
        or get("chunking_fingerprint", "")
        or metadata.get("chunking_fingerprint")
        or ""
    )
    if not generation or not manifest_id or not extraction_fingerprint or not chunking_fingerprint:
        raise ValueError("chunk citation metadata is incomplete")
    metadata_generation = str(metadata.get("generation") or "")
    metadata_manifest_id = str(metadata.get("manifest_id") or "")
    metadata_extraction = str(metadata.get("extraction_fingerprint") or "")
    metadata_chunking = str(metadata.get("chunking_fingerprint") or "")
    if (
        (metadata_generation and metadata_generation != generation)
        or (metadata_manifest_id and metadata_manifest_id != manifest_id)
        or (metadata_extraction and metadata_extraction != extraction_fingerprint)
        or (metadata_chunking and metadata_chunking != chunking_fingerprint)
    ):
        raise ValueError("chunk citation metadata does not match its validated identity")
    body = str(metadata.get("body_text") or get("body_text", get("text", "")) or "")
    source_element_ids = list(
        get("source_element_ids", None)
        or metadata.get("source_element_ids")
        or []
    )
    table_id = metadata.get("table_id") or get("table_id")
    section_id = metadata.get("section_id") or get("section_id")
    sentence_ids = list(
        metadata.get("sentence_ids")
        or get("sentence_ids", None)
        or []
    )
    file_name = (
        _thread_file_name(get("file_hash"), document_lookup)
        or str(
            metadata.get("file_name")
            or get("file_name", None)
            or metadata.get("title")
            or get("title", None)
            or ""
        ).strip()
        or None
    )
    return {
        "source_id": source_id,
        "file_hash": get("file_hash"),
        "file_name": file_name,
        "title": file_name,
        "parent_id": get("section_id"),
        "chunk_id": get("chunk_id"),
        "text": body[:200] + ("..." if len(body) > 200 else ""),
        "page_start": get("page_start") or (min(pages) if pages else None),
        "page_end": get("page_end") or (max(pages) if pages else None),
        "pages": pages,
        "source_element_ids": source_element_ids,
        "tags": list(metadata.get("tags") or get("tags", []) or []),
        "tag_provenance": dict(metadata.get("tag_provenance") or {}),
        "heading_path": list(metadata.get("heading_path") or get("heading_path", []) or []),
        "table_id": table_id,
        "section_id": section_id,
        "sentence_ids": [str(value) for value in sentence_ids],
        "generation": generation,
        "manifest_id": manifest_id,
        "extraction_fingerprint": extraction_fingerprint,
        "chunking_fingerprint": chunking_fingerprint,
        "score": score,
        "evidence_role": role,
    }


def _stable_chunk_source_id(chunk: Any, embedding_model: str) -> str:
    chunk_id = str(getattr(chunk, "chunk_id", "") or "")
    file_hash = str(getattr(chunk, "file_hash", "") or "")
    from app.services.document_pipeline import stable_source_id
    generation = str(getattr(chunk, "generation", "") or "")
    if not file_hash or not generation or not chunk_id:
        raise ValueError("chunk citation metadata is incomplete")
    return stable_source_id(file_hash, generation, chunk_id)


async def _schedule_document_repair(
    *,
    file_hash: str,
    embedding_model: str,
    thread_id: str,
    readiness: dict[str, Any],
) -> bool:
    from app.services.embedding_materialization_service import enqueue_document_embedding_if_needed

    job = readiness.get("thread_job")
    if job is not None and job.status == "failed" and readiness.get("reason") == "thread_job_failed":
        return False
    await enqueue_document_embedding_if_needed(
        file_hash=file_hash,
        thread_id=thread_id,
        embedding_model=embedding_model,
        readiness=readiness,
    )
    return True


async def search_knowledge(request: SearchKnowledgeRequest, context: ToolInvocationContext, *, services: DefaultToolServices | None = None):
    started = tool_started()
    tool_name = "search_knowledge"
    services = services or get_tool_services()
    try:
        context = await _with_thread_embedding(context) or context
        if not context.thread_id or not context.embedding_model:
            return make_tool_result(tool_name=tool_name, content="No thread context found.", context=context, started=started, warnings=[ToolWarningCode.MISSING_THREAD_CONTEXT])
        lookup, file_hashes = await _scoped_files(context, request.document_id, services)
        if not file_hashes:
            return make_tool_result(tool_name=tool_name, content="No documents are linked to this thread yet.", context=context, started=started, warnings=[ToolWarningCode.NO_THREAD_DOCUMENTS])
        repo = get_canonical_document_repo()
        from app.services.document_projection_service import evaluate_retrieval_readiness
        ready_manifests = []
        repair_scheduled = False
        skipped_failed_files: list[str] = []
        for file_hash in file_hashes:
            readiness = await evaluate_retrieval_readiness(
                file_hash,
                context.embedding_model,
                thread_id=context.thread_id,
            )
            if readiness.get("ready") and readiness.get("manifest") is not None:
                ready_manifests.append(readiness["manifest"])
                continue
            scheduled = await _schedule_document_repair(
                file_hash=file_hash,
                embedding_model=context.embedding_model,
                thread_id=context.thread_id,
                readiness=readiness,
            )
            if not scheduled:
                skipped_failed_files.append(file_hash)
                continue
            repair_scheduled = True
        if not ready_manifests:
            return make_tool_result(tool_name=tool_name, content="Document index is not ready for this thread.", context=context, started=started, warnings=[ToolWarningCode.MISSING_DOCUMENT_VECTORS, ToolWarningCode.INDEXING_IN_PROGRESS], artifacts={"readiness": "indexing", "repair_scheduled": repair_scheduled})
        ready_file_hashes = [manifest.file_hash for manifest in ready_manifests]
        repo = get_canonical_document_repo()
        scoped_section_ids: set[str] = set()
        if request.section_id:
            for manifest in ready_manifests:
                scoped_section_ids.update(
                    await repo.get_descendant_section_ids(
                        manifest.file_hash,
                        manifest.generation,
                        request.section_id,
                    )
                )
        query_vector = await services.embed(context.embedding_model, request.query)
        requested_pages = list(request.filters.pages)
        candidate_limit = min(1000, max(100, request.max_results * 20))
        raw = await services.vector_db().search_knowledge_sources(
            thread_id=context.thread_id, query_vector=query_vector, embedding_model=context.embedding_model,
            limit=candidate_limit,
            file_hash=ready_file_hashes[0] if len(ready_file_hashes) == 1 else None,
            file_hashes=ready_file_hashes if len(ready_file_hashes) > 1 else None,
            query_text=request.query,
            pages=requested_pages,
            filters={
                "source_types": list(request.filters.source_types),
                "section_ids": sorted(scoped_section_ids),
                "tags": list(request.filters.tags),
                "manifest_ids": [manifest.manifest_id for manifest in ready_manifests],
                "generations": sorted({str(manifest.generation) for manifest in ready_manifests}),
            },
        )
        if not raw:
            return make_tool_result(tool_name=tool_name, content="No relevant content matched the requested document filters.", context=context, started=started, warnings=[ToolWarningCode.NO_RELEVANT_CONTENT], artifacts={"readiness": "ready", "repair_scheduled": repair_scheduled})
        if context.use_reranker and raw:
            raw = await services.rerank(request.query, raw)
        if request.section_id:
            raw = [
                item for item in raw
                if (item.get("metadata") or {}).get("section_id") in scoped_section_ids
                or item.get("section_id") in scoped_section_ids
            ]
        if request.filters.source_types:
            allowed_types = set(request.filters.source_types)
            raw = [item for item in raw if str(item.get("source_kind") or (item.get("metadata") or {}).get("source_kind") or "pdf") in allowed_types]
        if request.filters.tags:
            wanted_tags = set(request.filters.tags)
            raw = [item for item in raw if wanted_tags.intersection(set((item.get("metadata") or {}).get("tags") or item.get("tags") or []))]
        if requested_pages:
            wanted = set(requested_pages)
            def overlaps_requested_page(item: dict[str, Any]) -> bool:
                metadata = item.get("metadata") or {}
                page_start = item.get("page_start") or metadata.get("page_start")
                page_end = item.get("page_end") or metadata.get("page_end")
                if page_start is not None and page_end is not None:
                    return any(int(page_start) <= page <= int(page_end) for page in wanted)
                return bool(wanted.intersection(_normalise_pages(metadata.get("pages") or item.get("pages"))))
            raw = [item for item in raw if overlaps_requested_page(item)]
        if not raw:
            return make_tool_result(tool_name=tool_name, content="No relevant content matched the requested document filters.", context=context, started=started, warnings=[ToolWarningCode.NO_RELEVANT_CONTENT])

        if request.level == "chunk" and context.embedding_model:
            raw = await expand_synthetic_sentence_siblings(raw, embedding_model=context.embedding_model)

        if request.level == "chunk":
            reading_groups = reassemble_document_chunks_by_reading_order(raw)
            selected_groups: list[list[dict[str, Any]]] = []
            selected_count = 0
            for group in reading_groups:
                if selected_count >= request.max_results:
                    break
                if selected_count + len(group) > request.max_results:
                    selected_groups.append(group[: request.max_results - selected_count])
                    break
                selected_groups.append(group)
                selected_count += len(group)
            matches = [item for group in selected_groups for item in group]
        else:
            groups: dict[str, dict[str, Any]] = {}
            for item in raw:
                metadata = item.get("metadata") or {}
                file_hash = str(item.get("file_hash") or "")
                section_key = request.section_id if request.section_id else metadata.get("section_id") or file_hash
                key = file_hash if request.level == "document" else f"{file_hash}:{section_key}"
                if not file_hash or not section_key or not key:
                    continue
                group = groups.setdefault(str(key), {
                    "score": 0.0,
                    "file_hash": file_hash,
                    "section_id": metadata.get("section_id") if request.level == "section" else None,
                    "manifest_id": item.get("manifest_id") or metadata.get("manifest_id"),
                    "generation": item.get("generation") or metadata.get("generation"),
                    "extraction_fingerprint": metadata.get("extraction_fingerprint"),
                    "heading_path": metadata.get("heading_path") or [],
                    "pages": set(),
                    "source_element_ids": set(),
                    "text": item.get("text", ""),
                })
                group["score"] = max(float(group["score"] or 0), float(item.get("rerank_score", item.get("score", 0)) or 0))
                group["pages"].update(_normalise_pages(metadata.get("pages") or item.get("pages") or []))
                group["source_element_ids"].update(metadata.get("source_element_ids") or [])
            matches = sorted(groups.values(), key=lambda item: item["score"], reverse=True)[:request.max_results]

        sources: list[dict[str, Any]] = []
        content_parts: list[str] = []
        content_source_indexes: list[list[int]] = []
        evidence_segments: list[dict[str, Any]] = []
        if request.level == "chunk":
            for group in selected_groups:
                group_sources: list[dict[str, Any]] = []
                for item in group:
                    metadata = item.get("metadata") or {}
                    body = str(
                        metadata.get("body_text")
                        or item.get("body_text")
                        or item.get("text")
                        or ""
                    )
                    source = _source_from_chunk(
                        item,
                        score=item.get("rerank_score", item.get("score")),
                        document_lookup=lookup,
                    )
                    group_sources.append(source)
                    sources.append(source)
                    if segment := evidence_segment(
                        kind="document",
                        content=body,
                        source=source,
                        raw_score=source.get("score"),
                    ):
                        evidence_segments.append(segment)
                combined_text = _combine_group_bodies(group)
                source_ids = ", ".join(str(source["source_id"]) for source in group_sources)
                page_values = [source.get("page_start") for source in group_sources if source.get("page_start") is not None]
                pages_label = str(page_values[0]) if page_values and len(set(page_values)) == 1 else "?"
                if len(group_sources) == 1:
                    header = f"[Source {source_ids} | pages {pages_label}]"
                else:
                    header = f"[Sources: {source_ids} | pages {pages_label}]"
                content_parts.append(f"{header}\n{combined_text}")
                start_index = len(sources) - len(group_sources)
                content_source_indexes.append(list(range(start_index, len(sources))))
        else:
            section_cache: dict[tuple[str, str], Any] = {}
            file_cache: dict[str, Any] = {}
            for item in matches:
                file_hash = str(item.get("file_hash") or "")
                section_id = request.section_id if request.level == "section" and request.section_id else item.get("section_id")
                if file_hash not in file_cache:
                    from app.db import get_file
                    file_cache[file_hash] = await get_file(file_hash)
                file_record = file_cache[file_hash]
                canonical = await repo.get(file_hash)
                source_metadata = dict(getattr(canonical, "source_metadata_json", None) or {}) if canonical else {}
                payload = getattr(canonical, "document_json", None) if canonical else {}
                title = (
                    getattr(file_record, "file_name", None)
                    or source_metadata.get("original_title")
                    or (payload or {}).get("filename")
                    or file_hash
                )
                if request.level == "section" and section_id:
                    cache_key = (file_hash, str(section_id))
                    sections = section_cache.get(cache_key)
                    if sections is None:
                        sections = await repo.get_sections(file_hash)
                        section_cache[cache_key] = sections
                    section = next((value for value in sections if value.section_id == section_id), None)
                    title = section.title if section else section_id
                generation = str(item.get("generation") or "").strip()
                manifest_id = str(item.get("manifest_id") or "").strip()
                extraction_fingerprint = str(item.get("extraction_fingerprint") or "").strip()
                if not generation or not manifest_id or not extraction_fingerprint:
                    raise ValueError("document citation metadata is incomplete")
                source = {
                    "source_id": str(section_id if request.level == "section" and section_id else file_hash),
                    "file_hash": file_hash,
                    "parent_id": None,
                    "section_id": section_id if request.level == "section" else None,
                    "title": title,
                    "pages": _normalise_pages(item.get("pages") or []),
                    "source_element_ids": sorted(item.get("source_element_ids") or []),
                    "score": item.get("score"),
                    "evidence_role": "discovery",
                    "manifest_id": manifest_id,
                    "generation": generation,
                    "extraction_fingerprint": extraction_fingerprint,
                }
                sources.append(source)
                content_parts.append(f"[Discovery: {title}]\n{title}")
                preview = str(item.get("text") or title or "").strip()
                if segment := evidence_segment(
                    kind="document",
                    content=preview,
                    source=source,
                    raw_score=item.get("score"),
                ):
                    evidence_segments.append(segment)
        content, truncated = format_search_knowledge_content(
            sources,
            content_parts,
            content_source_indexes=content_source_indexes if request.level == "chunk" else None,
        )
        artifacts = {
            "matches": sources,
            "document_sources": sources,
            "evidence_segments": evidence_segments,
            "level": request.level,
            "readiness": "repair_in_progress" if repair_scheduled else "ready",
            "repair_scheduled": repair_scheduled,
            "truncated": truncated,
        }
        if skipped_failed_files:
            artifacts["skipped_failed_file_hashes"] = skipped_failed_files
        return make_tool_result(tool_name=tool_name, content=content, context=context, started=started, sources=sources, artifacts=artifacts, warnings=[ToolWarningCode.RESPONSE_TRUNCATED] if truncated else [])
    except EmbeddingTokenizerUnavailableError as exc:
        return make_tool_error_result(
            tool_name=tool_name,
            error=exc,
            context=context,
            started=started,
            user_message=str(exc),
            code="embedding_tokenizer_unavailable",
            evidence_gap=True,
        )
    except PermissionError as exc:
        return make_tool_error_result(tool_name=tool_name, error=exc, context=context, started=started, user_message=str(exc), code="document_scope_forbidden", evidence_gap=True)
    except Exception as exc:
        return make_tool_error_result(tool_name=tool_name, error=exc, context=context, started=started, user_message=f"Error searching attached documents: {exc}", evidence_gap=True)


async def inspect_document(request: InspectDocumentRequest, context: ToolInvocationContext, *, services: DefaultToolServices | None = None):
    started = tool_started()
    tool_name = "inspect_document"
    try:
        if not context.thread_id:
            return make_tool_result(tool_name=tool_name, content="No thread context found.", context=context, started=started, warnings=[ToolWarningCode.MISSING_THREAD_CONTEXT])
        await _scoped_files(context, request.document_id, services)
        repo = get_canonical_document_repo()
        from app.services.document_projection_service import DocumentConversionFailedError, evaluate_document_freshness
        freshness = await evaluate_document_freshness(request.document_id, context.embedding_model)
        canonical = freshness.get("canonical")
        if not freshness.get("canonical_ready"):
            if canonical is not None and canonical.status == "failed":
                raise DocumentConversionFailedError(
                    request.document_id,
                    dict(getattr(canonical, "failure_json", None) or {}).get("message")
                    or dict(getattr(canonical, "failure_json", None) or {}).get("error"),
                )
            from app.db import get_file
            from app.services.content_store import get_content_store, pdf_content_key
            from app.services.document_conversion_service import enqueue_pdf_conversion
            file = await get_file(request.document_id)
            store = get_content_store()
            data = await store.read(pdf_content_key(request.document_id))
            await enqueue_pdf_conversion(
                file_hash=request.document_id,
                data=data,
                file_name=file.file_name if file else f"{request.document_id}.pdf",
                force_rebuild=True,
                retry_failed=False,
            )
            return make_tool_result(tool_name=tool_name, content="Document conversion is not ready.", context=context, started=started, artifacts={"readiness": "conversion_in_progress", "repair_scheduled": bool(context.embedding_model)}, warnings=[ToolWarningCode.MISSING_DOCUMENT_VECTORS, ToolWarningCode.INDEXING_IN_PROGRESS])
        sections = await repo.get_sections(request.document_id, canonical.generation)
        section_filter: set[str] | None = None
        if request.section_id:
            section_filter = set(
                await repo.get_descendant_section_ids(
                    request.document_id,
                    canonical.generation,
                    request.section_id,
                )
            )
            sections = [item for item in sections if item.section_id in section_filter]
        offset = _cursor_offset(request.cursor)
        page = sections[offset:offset + request.page_size]
        entries = [{"section_id": item.section_id, "parent_id": item.parent_section_id, "title": item.title, "level": item.level, "heading_path": item.heading_path, "pages": [item.page_start, item.page_end], "expansion_targets": [item.section_id]} for item in page]
        elements = await repo.get_elements(request.document_id, canonical.generation)
        tables = sorted({str(item.element_id) for item in elements if item.element_type == "table"})
        next_cursor = _cursor(offset + len(page)) if offset + len(page) < len(sections) else None
        document_json = await repo.get(request.document_id)
        docling_json = (document_json.document_json or {}).get("docling") if document_json else None
        from app.services.document_visual_assets import collect_visual_assets, page_count_from_docling

        visual_assets = collect_visual_assets(
            elements,
            docling_json=docling_json if isinstance(docling_json, dict) else None,
            section_ids=section_filter,
        )
        page_count = page_count_from_docling(docling_json if isinstance(docling_json, dict) else None)
        content_payload = {
            "outline": entries,
            "page_count": page_count,
            "visual_assets": visual_assets,
        }
        artifacts = {
            "outline": entries,
            "page_count": page_count,
            "visual_assets": visual_assets,
            "tags": sorted({item.element_type for item in elements}),
            "tag_provenance": {item.element_type: "docling_label" for item in elements},
            "valid_expansion_targets": {
                "sections": [item.section_id for item in sections],
                "tables": tables,
            },
            "readiness": "ready",
            "continuation": next_cursor,
        }
        return make_tool_result(tool_name=tool_name, content=json.dumps(content_payload, ensure_ascii=False), context=context, started=started, artifacts=artifacts)
    except PermissionError as exc:
        return make_tool_error_result(tool_name=tool_name, error=exc, context=context, started=started, user_message=str(exc), code="document_scope_forbidden", evidence_gap=True)
    except Exception as exc:
        return make_tool_error_result(tool_name=tool_name, error=exc, context=context, started=started, user_message=f"Error inspecting document: {exc}")


async def _read_context_for_pages(
    request: ReadContextRequest,
    context: ToolInvocationContext,
    *,
    started,
    services: DefaultToolServices,
    requested_pages: list[int],
    page_coverage_gap_lines,
):
    tool_name = "read_context"
    document_id = str(request.document_id or "")
    page_set = set(requested_pages)
    try:
        lookup, _file_hashes = await _scoped_files(context, requested=document_id, services=services)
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
    resolve_embedding_tokenizer(context.embedding_model)
    from app.db import get_file_parsed_sentences
    from app.services.document_projection_service import evaluate_retrieval_readiness

    readiness = await evaluate_retrieval_readiness(
        document_id,
        context.embedding_model,
        thread_id=context.thread_id,
    )
    manifest = readiness.get("manifest")
    if not readiness.get("ready") or manifest is None:
        await _schedule_document_repair(
            file_hash=document_id,
            embedding_model=context.embedding_model,
            thread_id=context.thread_id,
            readiness=readiness,
        )
        return make_tool_result(
            tool_name=tool_name,
            content="Document index is not ready for page reads.",
            context=context,
            started=started,
            warnings=[ToolWarningCode.MISSING_DOCUMENT_VECTORS, ToolWarningCode.INDEXING_IN_PROGRESS],
            artifacts={"readiness": "repair_in_progress"},
        )
    repo = get_canonical_document_repo()
    canonical = await repo.get(document_id)
    if canonical is None or canonical.status != "completed":
        return make_tool_result(
            tool_name=tool_name,
            content="The document is not ready for page reads.",
            context=context,
            started=started,
            warnings=[ToolWarningCode.MISSING_DOCUMENT_VECTORS],
        )
    chunks = await repo.get_chunks(
        document_id,
        context.embedding_model,
        manifest_id=str(manifest.manifest_id),
    )
    overlapping = dedupe_chunks_by_id(
        sorted(
            [
                item
                for item in chunks
                if page_set.intersection(chunk_page_numbers(item))
            ],
            key=lambda item: int(item.chunk_order or 0),
        )
    )
    parsed = await get_file_parsed_sentences(document_id)
    printed = printed_page_labels(requested_pages, parsed)
    pages_with_text = sorted(
        {
            page
            for page in requested_pages
            for chunk in overlapping
            if page in chunk_page_numbers(chunk) and str(chunk.body_text or "").strip()
        }
    )
    pages_missing = [page for page in requested_pages if page not in pages_with_text]

    page_bodies: dict[int, str] = {}
    for page in requested_pages:
        parts: list[str] = []
        for chunk in overlapping:
            if page not in chunk_page_numbers(chunk):
                continue
            body = str(chunk.body_text or "").strip()
            if body:
                parts.append(body)
        if parts:
            label = printed.get(page)
            header = f"--- Page {page}" + (f" (printed {label})" if label else "") + " ---"
            page_bodies[page] = f"{header}\n" + "\n\n".join(parts)

    try:
        tokenizer_config, counter = resolve_embedding_tokenizer(context.embedding_model)
    except EmbeddingTokenizerUnavailableError:
        raise

    token_budget = request.token_budget
    manifest_id = str(manifest.manifest_id)
    source_version = str(getattr(manifest, "source_version", "") or "")
    if not source_version:
        raise ValueError("context manifest version metadata is incomplete")

    segments: list[tuple[Any | None, str, int]] = []
    for page in requested_pages:
        body_text = page_bodies.get(page)
        if not body_text:
            continue
        matching = [chunk for chunk in overlapping if page in chunk_page_numbers(chunk)]
        anchor = matching[0] if matching else None
        splits = counter.split(body_text, token_budget)
        if splits:
            for segment in splits:
                segments.append((anchor, segment, page))
        else:
            segments.append((anchor, body_text, page))

    cursor = _context_cursor_payload(request.cursor)
    offset = int(cursor.get("segment_index", 0))
    if request.cursor:
        mode = str(cursor.get("read_mode") or "source")
        if mode != "pages":
            raise ValueError("context continuation cursor does not match the requested page read")
        if (
            str(cursor.get("manifest_id")) != manifest_id
            or str(cursor.get("generation")) != str(canonical.generation)
            or str(cursor.get("source_version")) != source_version
            or str(cursor.get("document_id")) != document_id
            or list(cursor.get("pages") or []) != requested_pages
            or int(cursor.get("token_budget", -1)) != int(token_budget)
            or str(cursor.get("tokenizer_fingerprint")) != str(tokenizer_config.fingerprint)
        ):
            raise ValueError("context continuation cursor does not match the requested page read")

    total_segments = len(segments)
    segments = segments[offset:]
    parts: list[str] = []
    sources: list[dict[str, Any]] = []
    used = 0
    consumed = 0
    seen_chunk_ids: set[str] = set()
    pages_included: set[int] = set()
    pages_touched: set[int] = set()
    for _index, (chunk, body, page_no) in enumerate(segments):
        candidate = "\n\n".join([*parts, body])
        if counter.count(candidate) > token_budget:
            break
        provisional_sources = list(sources)
        if chunk is not None:
            chunk_id = str(chunk.chunk_id or "")
            if chunk_id not in seen_chunk_ids:
                provisional_sources.append(
                    _source_from_chunk(
                        chunk,
                        role="evidence",
                        generation=canonical.generation,
                        manifest_id=manifest_id,
                        extraction_fingerprint=canonical.extraction_fingerprint,
                        chunking_fingerprint=str(getattr(manifest, "chunking_fingerprint", "") or ""),
                        document_lookup=lookup,
                    )
                )
        would_truncate = _index < len(segments) - 1
        preview_next_cursor = (
            _context_cursor(
                manifest_id=manifest_id,
                generation=str(canonical.generation),
                source_version=source_version,
                token_budget=token_budget,
                tokenizer_fingerprint=tokenizer_config.fingerprint,
                segment_index=offset + consumed + 1,
                read_mode="pages",
                document_id=document_id,
                pages=requested_pages,
            )
            if would_truncate
            else None
        )
        preview_pages_included = set(pages_included)
        if page_no is not None:
            preview_pages_included.add(page_no)
        pages_unread = sorted(
            page
            for page in requested_pages
            if page not in preview_pages_included
            and page not in pages_missing
            and would_truncate
        )
        pages_partial_preview = _pages_partial_after_segment(
            pages_with_text=pages_with_text,
            overlapping=overlapping,
            requested_pages=requested_pages,
            offset=offset,
            pages_included=pages_included,
            pages_touched=pages_touched,
            seen_chunk_ids=seen_chunk_ids,
            chunk=chunk,
            page_no=page_no,
            truncated=would_truncate,
        )
        coverage_preview = {
            "document_id": document_id,
            "requested_pages": requested_pages,
            "pages_with_text": pages_with_text,
            "pages_missing": pages_missing,
            "pages_partial": pages_partial_preview,
            "printed_page_labels": printed,
            "pages_unread": pages_unread,
        }
        gap_lines_preview = page_coverage_gap_lines(coverage_preview)
        preview_artifacts: dict[str, Any] = {
            "readiness": "ready",
            "read_mode": "pages",
            "token_count": counter.count(candidate),
            "page_coverage": coverage_preview,
        }
        if gap_lines_preview:
            preview_artifacts["coverage_gaps"] = gap_lines_preview
        if not _read_context_transport_fits(
            content=candidate,
            sources=provisional_sources[:200],
            warnings=[ToolWarningCode.RESPONSE_TRUNCATED.value] if preview_next_cursor else [],
            artifacts=preview_artifacts,
            tool_name=tool_name,
            context=context,
            started=started,
            token_budget=token_budget,
            read_mode="pages",
            next_cursor=preview_next_cursor,
        ):
            if not parts:
                return make_tool_error_result(
                    tool_name=tool_name,
                    error=ValueError("read_context segment exceeds transport limits"),
                    context=context,
                    started=started,
                    user_message="A single evidence segment exceeds the tool response size limit.",
                    code=ToolErrorCode.RESULT_TOO_LARGE.value,
                    evidence_gap=True,
                )
            break
        parts.append(body)
        used = counter.count(candidate)
        consumed += 1
        if page_no is not None:
            pages_touched.add(page_no)
            pages_included.add(page_no)
        if chunk is not None:
            chunk_id = str(chunk.chunk_id or "")
            if chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk_id)
                sources.append(
                    _source_from_chunk(
                        chunk,
                        role="evidence",
                        generation=canonical.generation,
                        manifest_id=manifest_id,
                        extraction_fingerprint=canonical.extraction_fingerprint,
                        chunking_fingerprint=str(getattr(manifest, "chunking_fingerprint", "") or ""),
                        document_lookup=lookup,
                    )
                )

    truncated = offset + consumed < total_segments
    pages_partial: list[int] = []
    if truncated:
        for page in pages_with_text:
            page_chunks = [item for item in overlapping if page in chunk_page_numbers(item)]
            included = {str(item.chunk_id) for item in page_chunks if str(item.chunk_id) in seen_chunk_ids}
            if page in pages_touched and len(included) < len({str(item.chunk_id) for item in page_chunks}):
                pages_partial.append(page)
            elif page not in pages_included and page in requested_pages[offset:]:
                pages_partial.append(page)

    next_cursor = (
        _context_cursor(
            manifest_id=manifest_id,
            generation=str(canonical.generation),
            source_version=source_version,
            token_budget=token_budget,
            tokenizer_fingerprint=tokenizer_config.fingerprint,
            segment_index=offset + consumed,
            read_mode="pages",
            document_id=document_id,
            pages=requested_pages,
        )
        if truncated
        else None
    )
    coverage = {
        "document_id": document_id,
        "requested_pages": requested_pages,
        "pages_with_text": pages_with_text,
        "pages_missing": pages_missing,
        "pages_partial": sorted(set(pages_partial)),
        "printed_page_labels": printed,
        "pages_unread": sorted(
            page
            for page in requested_pages
            if page not in pages_included and page not in pages_missing and truncated
        ),
    }
    content = "\n\n".join(parts)
    if truncated and next_cursor:
        content += (
            f"\n\n[Response truncated at {token_budget} tokens. "
            f"Call read_context again with the same document_id, pages, "
            f"and cursor={next_cursor!r} to continue.]"
        )
    gap_lines = page_coverage_gap_lines(coverage)
    artifacts = {
        "readiness": "ready",
        "token_count": used,
        "truncated": truncated,
        "continuation": next_cursor,
        "page_coverage": coverage,
        "read_mode": "pages",
    }
    if gap_lines:
        artifacts["coverage_gaps"] = gap_lines
    warnings = [ToolWarningCode.RESPONSE_TRUNCATED] if truncated else []
    return make_tool_result(
        tool_name=tool_name,
        content=content or "No text was indexed for the requested page range.",
        context=context,
        started=started,
        sources=sources[:200],
        artifacts=artifacts,
        warnings=warnings,
    )


async def read_context(request: ReadContextRequest, context: ToolInvocationContext, *, services: DefaultToolServices | None = None):
    started = tool_started()
    tool_name = "read_context"
    services = services or get_tool_services()
    try:
        context = await _with_thread_embedding(context) or context
        if not context.thread_id or not context.embedding_model:
            return make_tool_result(tool_name=tool_name, content="No thread context found.", context=context, started=started, warnings=[ToolWarningCode.MISSING_THREAD_CONTEXT])
        from runtime_protocol.read_context_pages import parse_pages_spec, page_coverage_gap_lines

        requested_pages = parse_pages_spec(request.pages) if request.pages is not None else []
        if requested_pages:
            return await _read_context_for_pages(
                request,
                context,
                started=started,
                services=services,
                requested_pages=requested_pages,
                page_coverage_gap_lines=page_coverage_gap_lines,
            )
        lookup, file_hashes = await _scoped_files(context, services=services)
        # Context reads depend on the same exact tokenizer as indexing. Resolve
        # it before any stale-document repair can be queued.
        resolve_embedding_tokenizer(context.embedding_model)
        from app.services.document_projection_service import evaluate_retrieval_readiness
        repo = get_canonical_document_repo()
        selected = []
        source_section_files: set[str] = set()
        source_anchors = []
        repair_scheduled = False
        for file_hash in file_hashes:
            freshness = await evaluate_retrieval_readiness(
                file_hash,
                context.embedding_model,
                thread_id=context.thread_id,
            )
            manifest = freshness.get("manifest")
            if not freshness.get("ready") or manifest is None:
                await _schedule_document_repair(
                    file_hash=file_hash,
                    embedding_model=context.embedding_model,
                    thread_id=context.thread_id,
                    readiness=freshness,
                )
                repair_scheduled = True
                continue
            canonical = await repo.get(file_hash)
            manifest_id = str(manifest.manifest_id)
            candidates = []
            if request.source_id.startswith("src_"):
                candidates = await repo.get_chunks_by_source_id(
                    request.source_id,
                    context.embedding_model,
                    file_hash=file_hash,
                    manifest_id=manifest_id,
                )
            if not candidates:
                candidates = await repo.get_chunks(
                    file_hash,
                    context.embedding_model,
                    manifest_id=manifest_id,
                )
            if canonical and canonical.status == "completed":
                section_ids = {
                    str(section.section_id)
                    for section in await repo.get_sections(file_hash, canonical.generation)
                }
                if request.source_id in section_ids:
                    descendant_ids = set(
                        await repo.get_descendant_section_ids(
                            file_hash,
                            canonical.generation,
                            request.source_id,
                        )
                    )
                    section_candidates = [
                        item for item in candidates
                        if str(item.section_id or "") in descendant_ids
                    ]
                    source_section_files.add(file_hash)
                    selected.extend(section_candidates)
                    source_anchors.append(next(iter(section_candidates), None))
                    continue
            matches = [
                item for item in candidates
                if (
                    item.source_id == request.source_id
                    or item.chunk_id == request.source_id
                    or item.section_id == request.source_id
                    or item.table_id == request.source_id
                )
            ]
            selected.extend(matches)
            source_anchors.append(next(iter(matches), None))
        if not selected and repair_scheduled:
            return make_tool_result(tool_name=tool_name, content="Document context is being repaired.", context=context, started=started, warnings=[ToolWarningCode.MISSING_DOCUMENT_VECTORS, ToolWarningCode.INDEXING_IN_PROGRESS], artifacts={"readiness": "repair_in_progress", "repair_scheduled": True})
        if not selected:
            return make_tool_result(tool_name=tool_name, content="The requested source is not available in this thread.", context=context, started=started, warnings=[ToolWarningCode.NO_RELEVANT_CONTENT])
        source_chunk = next((item for item in source_anchors if item is not None), selected[0])
        canonical = await repo.get(source_chunk.file_hash)
        selected_manifest = await repo.get_manifest_by_id(str(source_chunk.manifest_id))
        if selected_manifest is None:
            raise ValueError("context manifest is not available for the requested evidence")
        manifest_id = str(selected_manifest.manifest_id)
        source_generation = canonical.generation if canonical and canonical.status == "completed" else ""
        source_is_section = bool(source_section_files) or any(item.section_id == request.source_id for item in selected)
        source_is_table = any(item.table_id == request.source_id for item in selected)
        if (request.expansion == "section" or (request.expansion == "chunk" and source_is_section)) and (source_is_section or source_chunk.section_id):
            section_id = request.source_id if source_is_section else source_chunk.section_id
            section_ids = set(
                await repo.get_descendant_section_ids(
                    source_chunk.file_hash,
                    source_generation,
                    section_id,
                )
            ) if source_is_section else {section_id}
            chunks = await repo.get_chunks(source_chunk.file_hash, context.embedding_model, manifest_id=manifest_id, section_ids=section_ids)
        elif (request.expansion == "table" or (request.expansion == "chunk" and source_is_table)) and source_chunk.table_id:
            table_id = request.source_id if source_is_table else source_chunk.table_id
            chunks = await repo.get_chunks(source_chunk.file_hash, context.embedding_model, manifest_id=manifest_id, table_id=table_id)
        else:
            chunks = [source_chunk]
        try:
            tokenizer_config, counter = resolve_embedding_tokenizer(context.embedding_model)
        except EmbeddingTokenizerUnavailableError:
            raise
        token_budget = request.token_budget
        source_version = str(getattr(selected_manifest, "source_version", "") or "")
        if not source_version:
            raise ValueError("context manifest version metadata is incomplete")
        ordered_chunks = sorted(chunks, key=lambda item: int(item.chunk_order or 0))
        anchor_index = next((index for index, item in enumerate(ordered_chunks) if item.chunk_id == source_chunk.chunk_id), None)
        if anchor_index is None:
            raise ValueError("requested evidence is not present in the selected manifest")
        expansion_order = [ordered_chunks[anchor_index]]
        for distance in range(1, len(ordered_chunks)):
            for index in (anchor_index - distance, anchor_index + distance):
                if 0 <= index < len(ordered_chunks):
                    expansion_order.append(ordered_chunks[index])
        segments: list[tuple[Any, str]] = []
        for chunk in expansion_order:
            body = str(chunk.body_text or "").strip()
            if not body:
                continue
            segments.extend((chunk, segment) for segment in counter.split(body, token_budget))
        cursor = _context_cursor_payload(request.cursor)
        offset = int(cursor.get("segment_index", 0))
        if request.cursor and str(cursor.get("read_mode") or "source") != "source":
            raise ValueError("context continuation cursor does not match the requested evidence")
        if request.cursor and (
            str(cursor.get("manifest_id")) != manifest_id
            or str(cursor.get("generation")) != str(canonical.generation)
            or str(cursor.get("source_version")) != source_version
            or str(cursor.get("anchor_chunk_id")) != str(source_chunk.chunk_id)
            or str(cursor.get("expansion")) != request.expansion
            or int(cursor.get("token_budget", -1)) != int(token_budget)
            or str(cursor.get("tokenizer_fingerprint")) != str(tokenizer_config.fingerprint)
        ):
            raise ValueError("context continuation cursor does not match the requested evidence")
        total_segments = len(segments)
        segments = segments[offset:]
        parts: list[str] = []
        sources: list[dict[str, Any]] = []
        used = 0
        consumed = 0
        for index, (chunk, body) in enumerate(segments):
            candidate = "\n\n".join([*parts, body])
            if counter.count(candidate) > token_budget:
                break
            evidence = chunk.chunk_id == source_chunk.chunk_id or chunk.source_id == source_chunk.source_id
            provisional_sources = [
                *sources,
                _source_from_chunk(
                    chunk,
                    role="evidence" if evidence else "surrounding_context",
                    generation=canonical.generation,
                    manifest_id=manifest_id,
                    extraction_fingerprint=canonical.extraction_fingerprint,
                    chunking_fingerprint=str(selected_manifest.chunking_fingerprint or ""),
                    document_lookup=lookup,
                ),
            ]
            preview_next_cursor = (
                _context_cursor(
                    manifest_id=manifest_id,
                    generation=str(canonical.generation),
                    source_version=source_version,
                    anchor_chunk_id=str(source_chunk.chunk_id),
                    expansion=request.expansion,
                    token_budget=token_budget,
                    tokenizer_fingerprint=tokenizer_config.fingerprint,
                    segment_index=offset + consumed + 1,
                )
                if index < len(segments) - 1
                else None
            )
            if not _read_context_transport_fits(
                content=candidate,
                sources=provisional_sources,
                warnings=[ToolWarningCode.RESPONSE_TRUNCATED.value] if preview_next_cursor else [],
                artifacts={
                    "expansion": request.expansion,
                    "readiness": "ready",
                    "token_count": counter.count(candidate),
                    "original_evidence_source_id": request.source_id,
                },
                tool_name=tool_name,
                context=context,
                started=started,
                token_budget=token_budget,
                read_mode="source",
                next_cursor=preview_next_cursor,
            ):
                if not parts:
                    return make_tool_error_result(
                        tool_name=tool_name,
                        error=ValueError("read_context segment exceeds transport limits"),
                        context=context,
                        started=started,
                        user_message="A single evidence segment exceeds the tool response size limit.",
                        code=ToolErrorCode.RESULT_TOO_LARGE.value,
                        evidence_gap=True,
                    )
                break
            parts.append(body)
            used = counter.count(candidate)
            sources.append(provisional_sources[-1])
            consumed += 1
        content = "\n\n".join(parts)
        truncated_source = offset + consumed < total_segments
        next_cursor = (
            _context_cursor(
                manifest_id=manifest_id,
                generation=str(canonical.generation),
                source_version=source_version,
                anchor_chunk_id=str(source_chunk.chunk_id),
                expansion=request.expansion,
                token_budget=token_budget,
                tokenizer_fingerprint=tokenizer_config.fingerprint,
                segment_index=offset + consumed,
            )
            if truncated_source else None
        )
        if truncated_source and next_cursor:
            content += (
                f"\n\n[Response truncated at {token_budget} tokens or transport limits. "
                f"Call read_context again with the same source_id, expansion, "
                f"and cursor={next_cursor!r} to continue.]"
            )
        artifacts = {
            "expansion": request.expansion,
            "readiness": "ready",
            "token_count": used,
            "truncated": next_cursor is not None,
            "continuation": next_cursor,
            "original_evidence_source_id": request.source_id,
        }
        warnings = [ToolWarningCode.RESPONSE_TRUNCATED] if artifacts["truncated"] else []
        return make_tool_result(tool_name=tool_name, content=content, context=context, started=started, sources=sources, artifacts=artifacts, warnings=warnings)
    except EmbeddingTokenizerUnavailableError as exc:
        return make_tool_error_result(tool_name=tool_name, error=exc, context=context, started=started, user_message=str(exc), code="embedding_tokenizer_unavailable", evidence_gap=True)
    except PermissionError as exc:
        return make_tool_error_result(tool_name=tool_name, error=exc, context=context, started=started, user_message=str(exc), code="document_scope_forbidden", evidence_gap=True)
    except Exception as exc:
        return make_tool_error_result(tool_name=tool_name, error=exc, context=context, started=started, user_message=f"Error reading document context: {exc}")


__all__ = ["inspect_document", "read_context", "search_knowledge"]

