"""Shared task evidence manifest flattening for runtime and product layers."""

from __future__ import annotations

from typing import Any, Mapping

from runtime_protocol.canvas_citation_catalog import cite_id_for_retrieval_source

# Upper bound for persisting subagent tool_output bodies (UTF-8 bytes).
MAX_PERSISTED_TOOL_OUTPUT_BYTES = 4_194_304

# Shared with product todo / subagent result summary truncation.
SUBAGENT_RESULT_SUMMARY_MAX_CHARS = 12_000

READ_CONTEXT_TOKEN_BUDGET_MIN = 1
READ_CONTEXT_TOKEN_BUDGET_MAX = 8_000


def truncate_subagent_summary(text: str) -> str:
    return str(text or "")[:SUBAGENT_RESULT_SUMMARY_MAX_CHARS]


def _source_rows_from_refs(
    artifact_row: Mapping[str, Any],
    sources: Any,
) -> list[dict[str, Any]]:
    if not isinstance(sources, list):
        return []
    artifact_id = str(artifact_row.get("id") or artifact_row.get("artifact_id") or "").strip()
    rows: list[dict[str, Any]] = []
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        source_id = str(source.get("source_id") or "").strip() or cite_id_for_retrieval_source(source)
        if not source_id:
            continue
        row_id = f"{artifact_id}:{source_id}" if artifact_id else source_id
        rows.append({
            "id": row_id,
            "kind": "retrieval_source",
            "source_id": source_id,
            "artifact_id": artifact_id or None,
            "file_hash": source.get("file_hash") or source.get("document_id"),
            "file_name": source.get("file_name") or source.get("title"),
            "page_start": source.get("page_start") or source.get("page"),
            "page_end": source.get("page_end"),
            "chunk_id": source.get("chunk_id"),
            "provenance": {
                "origin": "tool_output_source",
                "parent_artifact_id": artifact_id or None,
            },
        })
    return rows


def flatten_task_evidence_manifest(entries: Any) -> list[dict[str, Any]]:
    """Expand tool_output rows with per-source citeable manifest entries."""

    if not isinstance(entries, list):
        return []
    flattened: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        artifact_row = dict(entry)
        artifact_id = str(artifact_row.get("id") or artifact_row.get("artifact_id") or "").strip()
        dedupe = artifact_id or str(artifact_row.get("source_id") or "")
        if dedupe and dedupe not in seen:
            seen.add(dedupe)
            flattened.append(artifact_row)
        source_refs = artifact_row.get("source_refs")
        sources: list[Any] = []
        if isinstance(source_refs, Mapping):
            sources = list(source_refs.get("sources") or [])
        elif isinstance(artifact_row.get("sources"), list):
            sources = list(artifact_row.get("sources") or [])
        for row in _source_rows_from_refs(artifact_row, sources):
            row_key = str(row.get("id") or row.get("source_id") or "")
            if row_key and row_key in seen:
                continue
            if row_key:
                seen.add(row_key)
            flattened.append(row)
    return flattened


def manifest_entries_for_grounding(manifest: Any) -> list[dict[str, Any]]:
    """Return manifest rows used for canvas grounding and citation catalogs."""

    return flatten_task_evidence_manifest(manifest)