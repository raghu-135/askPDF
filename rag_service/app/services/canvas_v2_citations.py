from __future__ import annotations

from typing import Any, Mapping

from runtime_protocol.evidence_contract import SOURCE_IDENTIFIER_PATTERN
from app.models.canvas_v2 import CanvasCitationV2


def _label_for_catalog_entry(entry: Mapping[str, Any]) -> str:
    for key in ("title", "label", "document_id", "file_name", "url"):
        value = entry.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()[:160]
    return str(entry.get("cite_id") or entry.get("source_id") or "Source")[:160]


def resolve_canvas_citations(
    cite_ids: list[str],
    catalog: Mapping[str, Mapping[str, Any]],
) -> list[CanvasCitationV2]:
    """Map cite ids to grounded citation records; raises ValueError on unknown ids."""

    resolved: list[CanvasCitationV2] = []
    for cite_id in cite_ids:
        key = str(cite_id or "").strip().lower()
        if not key:
            continue
        entry = catalog.get(key)
        if entry is None:
            raise ValueError(f"cite id not in thread catalog: {cite_id}")
        kind = str(entry.get("kind") or "document").strip().lower()
        if kind not in {"document", "web", "memory", "conversation"}:
            kind = "document"
        resolved.append(
            CanvasCitationV2(
                cite_id=key,
                kind=kind,  # type: ignore[arg-type]
                label=_label_for_catalog_entry(entry),
                file_hash=entry.get("file_hash") or entry.get("document_id"),
                sentence_id=entry.get("sentence_id"),
                url=entry.get("url"),
                memory_id=entry.get("memory_id"),
                message_id=entry.get("message_id"),
            )
        )
    return resolved


def normalize_citation_catalog(raw: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Accept agent-supplied cite catalog keyed by src_* ids."""

    if not isinstance(raw, Mapping):
        return {}
    catalog: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if not isinstance(value, Mapping):
            continue
        normalized = str(key).strip().lower()
        if not SOURCE_IDENTIFIER_PATTERN.fullmatch(normalized):
            continue
        catalog[normalized] = dict(value)
        catalog[normalized]["cite_id"] = normalized
    return catalog
