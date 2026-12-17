"""Resolve research_canvas citation catalogs from persisted run evidence."""

from __future__ import annotations

from typing import Any, Mapping

from sqlalchemy import select

from app.db.connection_sqlmodel import async_session_maker
from app.db.models_sqlmodel import AgentRun, ToolInvocation
from app.services.canvas_v2_citations import normalize_citation_catalog
from runtime_protocol.canvas_citation_catalog import (
    citation_catalog_from_retrieval_sources,
    merge_catalog_entry,
)

_RETRIEVAL_TOOL_NAMES = frozenset({
    "search_knowledge",
    "read_context",
    "search_web",
    "search_thread_events",
    "search_thread_conversation_history",
    "search_durable_memory",
    "memory_search",
})


def _append_sources(target: list[Mapping[str, Any]], value: Any) -> None:
    if not isinstance(value, list):
        return
    for item in value:
        if isinstance(item, Mapping):
            target.append(item)


def _sources_from_tool_result(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if payload.get("ok") is False:
        return []
    rows: list[Mapping[str, Any]] = []
    artifacts = payload.get("artifacts")
    if isinstance(artifacts, Mapping):
        _append_sources(rows, artifacts.get("document_sources"))
        _append_sources(rows, artifacts.get("web_sources"))
        evidence_segments = artifacts.get("evidence_segments")
        if isinstance(evidence_segments, list):
            for segment in evidence_segments:
                if not isinstance(segment, Mapping):
                    continue
                locator = segment.get("locator") if isinstance(segment.get("locator"), Mapping) else {}
                display = segment.get("display") if isinstance(segment.get("display"), Mapping) else {}
                row = {**locator, **display}
                sid = str(segment.get("source_id") or "").strip()
                if sid:
                    row["source_id"] = sid
                if row:
                    rows.append(row)
    _append_sources(rows, payload.get("sources"))
    return rows


def _sources_from_runtime_projection(metadata: Mapping[str, Any] | None) -> list[Mapping[str, Any]]:
    if not isinstance(metadata, Mapping):
        return []
    projection = metadata.get("projection")
    if not isinstance(projection, Mapping):
        return []
    runtime_result = projection.get("runtime_result")
    if not isinstance(runtime_result, Mapping):
        return []
    rows: list[Mapping[str, Any]] = []
    _append_sources(rows, runtime_result.get("document_sources"))
    _append_sources(rows, runtime_result.get("web_sources"))
    return rows


async def _persisted_run_id(run_id: str | None) -> str | None:
    run_key = str(run_id or "").strip()
    if not run_key:
        return None
    async with async_session_maker() as session:
        exists = await session.get(AgentRun, run_key)
    return run_key if exists is not None else None


async def load_retrieval_source_rows(
    *,
    run_id: str | None,
    thread_id: str | None = None,
) -> list[Mapping[str, Any]]:
    """Collect retrieval source dicts for a run from tool replay payloads and projection."""

    rows: list[Mapping[str, Any]] = []
    run_key = await _persisted_run_id(run_id)
    if not run_key:
        return rows
    async with async_session_maker() as session:
        run = await session.get(AgentRun, run_key)
        if run is not None:
            _append_sources(rows, _sources_from_runtime_projection(dict(run.run_metadata_json or {})))
        result = await session.execute(
            select(ToolInvocation).where(
                ToolInvocation.run_id == run_key,
                ToolInvocation.status == "completed",
            )
        )
        for invocation in result.scalars():
            if invocation.tool_name not in _RETRIEVAL_TOOL_NAMES:
                continue
            payload = invocation.result_json
            if not isinstance(payload, Mapping):
                continue
            rows.extend(_sources_from_tool_result(payload))
    if thread_id:
        _ = thread_id  # reserved for thread-scoped fallbacks
    return rows


def merge_citation_catalogs(
    *catalogs: Mapping[str, Mapping[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for catalog in catalogs:
        normalized = normalize_citation_catalog(catalog)
        for key, entry in normalized.items():
            if key in merged:
                merged[key] = merge_catalog_entry(merged[key], entry)
            else:
                merged[key] = dict(entry)
    return merged


async def resolve_research_canvas_citation_context(
    *,
    run_id: str | None,
    thread_id: str | None,
    request_catalog: Mapping[str, Any] | None,
    request_allowed: list[str] | None,
    limit: int = 200,
) -> tuple[dict[str, dict[str, Any]], set[str]]:
    """Merge caller-supplied cite data with run-scoped retrieval evidence."""

    retrieval_rows = await load_retrieval_source_rows(run_id=run_id, thread_id=thread_id)
    auto_catalog = citation_catalog_from_retrieval_sources(retrieval_rows, limit=limit)
    merged_catalog = merge_citation_catalogs(request_catalog, auto_catalog)
    allowed = {str(item).strip() for item in (request_allowed or []) if str(item).strip()}
    merged_allowed = allowed | set(merged_catalog.keys())
    return merged_catalog, merged_allowed