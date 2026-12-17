"""Build research_canvas citation catalogs from retrieval source rows and menus."""

from __future__ import annotations

import re
from typing import Any, Mapping
from urllib.parse import urlsplit


SOURCE_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,255}$")
_FILE_HASH_RE = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)


def _normalized_http_url(value: Any) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        parts = urlsplit(raw)
    except ValueError:
        return ""
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not parts.hostname:
        return ""
    path = parts.path or "/"
    return f"{scheme}://{parts.hostname.lower()}{path.rstrip('/') or '/'}"


def cite_id_for_retrieval_source(source: Mapping[str, Any]) -> str:
    """Prefer tool-returned source_id (src_…) before derived doc:/web: ids."""

    for key in ("source_id", "canonical_source_id", "id"):
        explicit = str(source.get(key) or "").strip()
        if explicit and SOURCE_IDENTIFIER_PATTERN.fullmatch(explicit):
            return explicit.lower()
    url = _normalized_http_url(source.get("url") or source.get("source_url") or source.get("link"))
    if url:
        return f"web:{url}"
    file_hash = str(source.get("file_hash") or source.get("document_id") or "").strip()
    if _FILE_HASH_RE.fullmatch(file_hash):
        chunk_id = source.get("chunk_id")
        if chunk_id not in (None, ""):
            token = str(chunk_id)
            locator = token if token.startswith(("c-", "s-")) else f"c-{token}"
            if SOURCE_IDENTIFIER_PATTERN.fullmatch(locator):
                return f"doc:{file_hash}:{locator}"
        sentence_ids = source.get("sentence_ids") or []
        if sentence_ids:
            try:
                locator = f"s-{int(sentence_ids[0])}"
                if SOURCE_IDENTIFIER_PATTERN.fullmatch(locator):
                    return f"doc:{file_hash}:{locator}"
            except (TypeError, ValueError):
                pass
        page = source.get("page_start") or source.get("page")
        if page not in (None, ""):
            try:
                locator = str(int(page))
                if SOURCE_IDENTIFIER_PATTERN.fullmatch(locator):
                    return f"doc:{file_hash}:{locator}"
            except (TypeError, ValueError):
                pass
        return f"doc:{file_hash}:0"
    return ""


def _first_sentence_id(source: Mapping[str, Any]) -> int | None:
    sentence_ids = source.get("sentence_ids") or []
    if sentence_ids:
        try:
            return int(sentence_ids[0])
        except (TypeError, ValueError):
            pass
    locator_sentence = source.get("sentence_id")
    if locator_sentence is not None:
        try:
            return int(locator_sentence)
        except (TypeError, ValueError):
            return None
    return None


def citation_catalog_entry_from_retrieval_source(
    source: Mapping[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    cite_id = cite_id_for_retrieval_source(source)
    if not cite_id:
        return None
    url = _normalized_http_url(source.get("url") or source.get("source_url") or source.get("link"))
    if cite_id.startswith("src_") and url:
        label = str(source.get("title") or source.get("file_name") or url)[:160]
        return cite_id, {"kind": "web", "label": label, "url": url}
    if cite_id.startswith("web:"):
        url = _normalized_http_url(source.get("url")) or cite_id[4:]
        label = str(source.get("title") or source.get("file_name") or url or "Web source")[:160]
        return cite_id, {"kind": "web", "label": label, "url": url}
    if cite_id.startswith("memory:"):
        memory_id = cite_id.removeprefix("memory:")
        label = str(source.get("title") or source.get("label") or "Memory")[:160]
        return cite_id, {"kind": "memory", "label": label, "memory_id": memory_id}
    if cite_id.startswith("conversation:"):
        message_id = cite_id.removeprefix("conversation:")
        label = str(source.get("title") or source.get("label") or "Conversation")[:160]
        return cite_id, {"kind": "conversation", "label": label, "message_id": message_id}
    entry: dict[str, Any] = {
        "kind": "document",
        "label": str(source.get("title") or source.get("file_name") or source.get("label") or "Source")[:160],
    }
    file_hash = source.get("file_hash") or source.get("document_id")
    if file_hash and _FILE_HASH_RE.fullmatch(str(file_hash).strip()):
        fh = str(file_hash).strip().lower()
        entry["file_hash"] = fh
        entry["document_id"] = fh
    elif cite_id.startswith("doc:"):
        parts = cite_id.split(":", 2)
        if len(parts) >= 2 and _FILE_HASH_RE.fullmatch(parts[1]):
            entry["file_hash"] = parts[1]
            entry["document_id"] = parts[1]
    page = source.get("page_start") or source.get("page")
    if page not in (None, ""):
        entry["page"] = page
    sentence_id = _first_sentence_id(source)
    if sentence_id is not None:
        entry["sentence_id"] = sentence_id
    return cite_id, entry


def merge_catalog_entry(existing: dict[str, Any], incoming: dict[str, Any]) -> dict[str, Any]:
    merged = dict(existing)
    for key, value in incoming.items():
        if value in (None, "") or key == "kind":
            continue
        if merged.get(key) in (None, ""):
            merged[key] = value
    if merged.get("kind") in (None, "") and incoming.get("kind"):
        merged["kind"] = incoming["kind"]
    return merged


def citation_catalog_from_retrieval_sources(
    sources: list[Mapping[str, Any]],
    *,
    limit: int = 200,
) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for raw in sources:
        if not isinstance(raw, Mapping):
            continue
        built = citation_catalog_entry_from_retrieval_source(raw)
        if built is None:
            continue
        cite_id, entry = built
        if cite_id in catalog:
            catalog[cite_id] = merge_catalog_entry(catalog[cite_id], entry)
        else:
            catalog[cite_id] = entry
        if len(catalog) >= limit:
            break
    return catalog


def citation_catalog_from_citation_menu(
    menu: list[Mapping[str, Any]],
    *,
    limit: int = 200,
) -> dict[str, dict[str, Any]]:
    """Build catalog entries from citation_menu_from_state rows."""

    sources: list[Mapping[str, Any]] = []
    for item in menu[:limit]:
        if not isinstance(item, Mapping):
            continue
        source_id = str(item.get("source_id") or "").strip()
        if not source_id:
            continue
        row: dict[str, Any] = {"source_id": source_id, "title": item.get("label")}
        if item.get("page") not in (None, ""):
            row["page"] = item.get("page")
            row["page_start"] = item.get("page")
        sentence_ids = item.get("sentence_ids") or []
        if sentence_ids:
            row["sentence_ids"] = sentence_ids
        if source_id.startswith("web:"):
            row["url"] = source_id[4:]
        sources.append(row)
    return citation_catalog_from_retrieval_sources(sources, limit=limit)