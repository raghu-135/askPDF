"""Serialize stored canvas specs into research_canvas revision context for quoted updates."""

from __future__ import annotations

import json
from typing import Any, Mapping


def build_revision_snapshot(
    *,
    canvas_id: str,
    lineage_head_id: str,
    title: str,
    spec: Mapping[str, Any],
) -> dict[str, Any]:
    if int(spec.get("schema_version") or 0) != 2:
        raise ValueError("canvas schema_version 2 is required for revision snapshots")
    source = str(spec.get("source") or "").strip()
    cite_ids = [
        str(item.get("cite_id") or "").strip().lower()
        for item in (spec.get("citations") or [])
        if isinstance(item, Mapping) and item.get("cite_id")
    ]
    draft = {
        "operation": "rewrite",
        "canvas_id": canvas_id,
        "title": str(spec.get("title") or title or "Research canvas").strip(),
        "format": spec.get("format") or "mdx",
        "source": source,
        "allowed_cite_ids": cite_ids,
    }
    return {
        "canvas_id": canvas_id,
        "lineage_head_id": lineage_head_id,
        "title": draft["title"],
        "claim_count": 0,
        "source_count": len(cite_ids),
        "publish_canvas_draft": draft,
        "research_canvas_baseline": draft,
        "source_ids": cite_ids,
    }


def format_quoted_canvas_revisions_for_prompt(revisions: list[Mapping[str, Any]], *, max_json_chars: int = 48_000) -> str:
    if not revisions:
        return ""
    blocks: list[str] = [
        "## Quoted canvas revision baseline",
        "",
        "The user quoted an existing canvas to revise. The baseline draft below reflects its current content.",
        "When the user asks to change this canvas, call `research_canvas` with `supersedes_id` set to the quoted "
        "canvas id and publish the full revised source that reflects their request. "
        "Preserve content the user did not ask to change.",
        "",
    ]
    for index, revision in enumerate(revisions, start=1):
        canvas_id = str(revision.get("canvas_id") or "").strip()
        head_id = str(revision.get("lineage_head_id") or "").strip()
        claim_count = int(revision.get("claim_count") or 0)
        source_count = int(revision.get("source_count") or 0)
        draft = revision.get("publish_canvas_draft") or {}
        encoded = json.dumps(draft, ensure_ascii=True, separators=(",", ":"))
        if len(encoded) > max_json_chars:
            encoded = encoded[: max_json_chars - 20] + "…[truncated]"
        blocks.extend([
            f"### Canvas {index}: `{canvas_id}` (lineage head `{head_id}`)",
            f"- Claims: {claim_count} — Sources: {source_count}",
            "```json",
            encoded,
            "```",
            "",
        ])
    return "\n".join(blocks).strip()