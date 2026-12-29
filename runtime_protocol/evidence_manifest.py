"""Shared task evidence manifest flattening for runtime and product layers."""

from __future__ import annotations

from typing import Any, Mapping

from runtime_protocol.canvas_citation_catalog import SOURCE_IDENTIFIER_PATTERN, cite_id_for_retrieval_source

# Upper bound for persisting subagent tool_output bodies (UTF-8 bytes).
MAX_PERSISTED_TOOL_OUTPUT_BYTES = 4_194_304

# Shared with product todo / subagent result summary truncation.
SUBAGENT_RESULT_SUMMARY_MAX_CHARS = 12_000

READ_CONTEXT_TOKEN_BUDGET_MIN = 1
READ_CONTEXT_TOKEN_BUDGET_MAX = 8_000

CONTENT_MANIFEST_KINDS = frozenset({"tool_output", "context_summary"})


def truncate_subagent_summary(text: str) -> str:
    return str(text or "")[:SUBAGENT_RESULT_SUMMARY_MAX_CHARS]


def citation_aliases_for_source(source: Mapping[str, Any]) -> set[str]:
    """All lowercase cite ids for one retrieval source (single source of truth for aliases)."""

    aliases: set[str] = set()
    primary = cite_id_for_retrieval_source(source)
    if primary:
        aliases.add(primary.lower())
    for key in ("source_id", "canonical_source_id", "id"):
        raw = str(source.get(key) or "").strip().lower()
        if not raw:
            continue
        if raw.startswith(("doc:", "web:", "src_", "memory:", "conversation:")):
            aliases.add(raw)
        elif SOURCE_IDENTIFIER_PATTERN.fullmatch(raw):
            aliases.add(raw)
    file_hash = str(source.get("file_hash") or source.get("document_id") or "").strip().lower()
    chunk_id = source.get("chunk_id")
    if file_hash and _FILE_HASH_OK(file_hash) and chunk_id not in (None, ""):
        token = str(chunk_id).strip()
        locator = token if token.startswith(("c-", "s-")) else f"c-{token}"
        if SOURCE_IDENTIFIER_PATTERN.fullmatch(locator):
            aliases.add(f"doc:{file_hash}:{locator}")
    return aliases


def _FILE_HASH_OK(value: str) -> bool:
    return len(value) == 32 and all(ch in "0123456789abcdef" for ch in value)


def citation_aliases_for_manifest_entry(entry: Mapping[str, Any]) -> set[str]:
    aliases: set[str] = set()
    kind = str(entry.get("kind") or "").strip()
    if kind == "retrieval_source":
        return citation_aliases_for_source(entry)
    if kind in CONTENT_MANIFEST_KINDS or not kind:
        source_refs = entry.get("source_refs")
        sources: list[Any] = []
        if isinstance(source_refs, Mapping):
            sources = list(source_refs.get("sources") or [])
        elif isinstance(entry.get("sources"), list):
            sources = list(entry.get("sources") or [])
        for source in sources:
            if isinstance(source, Mapping):
                aliases |= citation_aliases_for_source(source)
        if entry.get("source_id") or entry.get("chunk_id") or entry.get("file_hash"):
            aliases |= citation_aliases_for_source(entry)
    else:
        for key in ("source_id", "id", "canonical_source_id"):
            raw = str(entry.get(key) or "").strip().lower()
            if raw:
                aliases.add(raw)
    return aliases


def manifest_citation_id_set(manifest: Any) -> set[str]:
    """Lowercase cite ids for grounding, critic prompts, and canvas publish checks."""

    ids: set[str] = set()
    if not isinstance(manifest, list):
        return ids
    for entry in manifest:
        if isinstance(entry, Mapping):
            ids |= citation_aliases_for_manifest_entry(entry)
    for entry in manifest_entries_for_grounding(manifest):
        if isinstance(entry, Mapping):
            ids |= citation_aliases_for_manifest_entry(entry)
    return ids


def content_bearing_manifest_entries(manifest: Any) -> list[dict[str, Any]]:
    """Rows that require hash-checked artifact bodies for synthesis (not cite aliases)."""

    if not isinstance(manifest, list):
        return []
    rows: list[dict[str, Any]] = []
    for entry in manifest:
        if not isinstance(entry, Mapping):
            continue
        kind = str(entry.get("kind") or "").strip()
        if kind not in CONTENT_MANIFEST_KINDS:
            continue
        artifact_id = str(entry.get("id") or entry.get("artifact_id") or "").strip()
        if not artifact_id:
            continue
        rows.append(dict(entry))
    return rows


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
    """Expand tool_output rows with per-source citeable manifest entries (grounding only)."""

    if not isinstance(entries, list):
        return []
    flattened: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        kind = str(entry.get("kind") or "").strip()
        if kind == "retrieval_source":
            row_key = str(entry.get("source_id") or entry.get("id") or "")
            if row_key and row_key not in seen:
                seen.add(row_key)
                flattened.append(dict(entry))
            continue
        if kind and kind not in CONTENT_MANIFEST_KINDS:
            continue
        artifact_row = dict(entry)
        artifact_id = str(artifact_row.get("id") or artifact_row.get("artifact_id") or "").strip()
        if artifact_id and artifact_id not in seen:
            seen.add(artifact_id)
            flattened.append(artifact_row)
        source_refs = artifact_row.get("source_refs")
        sources: list[Any] = []
        if isinstance(source_refs, Mapping):
            sources = list(source_refs.get("sources") or [])
        elif isinstance(artifact_row.get("sources"), list):
            sources = list(artifact_row.get("sources") or [])
        for row in _source_rows_from_refs(artifact_row, sources):
            row_key = str(row.get("source_id") or row.get("id") or "")
            if row_key and row_key in seen:
                continue
            if row_key:
                seen.add(row_key)
            flattened.append(row)
    return flattened


def manifest_entries_for_grounding(manifest: Any) -> list[dict[str, Any]]:
    """Return manifest rows used for canvas grounding and citation catalogs."""

    return flatten_task_evidence_manifest(manifest)


def citation_menu_rows_from_manifest(manifest: Any, *, limit: int = 40) -> list[dict[str, Any]]:
    """Build citation menu rows using only cite ids from the shared alias contract."""

    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in manifest_entries_for_grounding(manifest):
        if not isinstance(entry, Mapping):
            continue
        cite_ids = sorted(citation_aliases_for_manifest_entry(entry))
        if not cite_ids:
            continue
        summary = entry.get("summary")
        label = str(
            entry.get("file_name")
            or entry.get("title")
            or (summary.get("title") if isinstance(summary, Mapping) else None)
            or "Evidence"
        )[:160]
        page = entry.get("page_start") or entry.get("page")
        sentence_ids = entry.get("sentence_ids") if isinstance(entry.get("sentence_ids"), list) else []
        for source_id in cite_ids:
            if source_id in seen:
                continue
            seen.add(source_id)
            rows.append({
                "source_id": source_id,
                "label": label,
                "page": page,
                "sentence_ids": sentence_ids[:5] if sentence_ids else [],
            })
            if len(rows) >= limit:
                return rows
    return rows