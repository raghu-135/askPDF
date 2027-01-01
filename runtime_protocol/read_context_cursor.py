"""Compact read_context continuation cursors shared by MCP and LangGraph."""

from __future__ import annotations

import base64
import json
from typing import Any, Literal

from runtime_protocol.mcp_tool_errors import ReadContextToolArgumentError
from runtime_protocol.read_context_pages import MAX_READ_CONTEXT_PAGES_SPAN, parse_pages_spec

READ_CONTEXT_CURSOR_VERSION = 4


def format_pages_compact(pages: list[int]) -> str:
    ordered = sorted({int(page) for page in pages if int(page) > 0})
    if not ordered:
        return ""
    ranges: list[str] = []
    start = prev = ordered[0]
    for page in ordered[1:]:
        if page == prev + 1:
            prev = page
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = page
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ",".join(ranges)


def encode_read_context_cursor(
    *,
    manifest_id: str,
    generation: str,
    source_version: str,
    token_budget: int,
    tokenizer_fingerprint: str,
    segment_index: int,
    read_mode: Literal["pages", "source"] = "source",
    source_id: str | None = None,
    anchor_chunk_id: str | None = None,
    expansion: str | None = None,
    document_id: str | None = None,
    pages: list[int] | None = None,
) -> str:
    payload: dict[str, Any] = {
        "v": READ_CONTEXT_CURSOR_VERSION,
        "rm": read_mode,
        "mid": str(manifest_id),
        "gen": str(generation),
        "sv": str(source_version),
        "tb": int(token_budget),
        "tf": str(tokenizer_fingerprint),
        "si": max(0, int(segment_index)),
    }
    if read_mode == "pages":
        page_list = list(pages or [])
        if len(page_list) > MAX_READ_CONTEXT_PAGES_SPAN:
            raise ValueError("pages may span at most 50 page numbers")
        payload["did"] = str(document_id or "")
        payload["pg"] = format_pages_compact(page_list)
    else:
        payload["sid"] = str(source_id or "")
        payload["ac"] = str(anchor_chunk_id or "")
        payload["ex"] = str(expansion or "chunk")
    return base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode()


def decode_read_context_cursor(value: str | None) -> dict[str, Any]:
    if not value:
        return {"segment_index": 0}
    try:
        decoded = json.loads(base64.urlsafe_b64decode(value.encode("ascii")).decode("utf-8"))
    except Exception as exc:
        raise ReadContextToolArgumentError("invalid context continuation cursor") from exc
    if not isinstance(decoded, dict) or int(decoded.get("v", 0)) != READ_CONTEXT_CURSOR_VERSION:
        raise ReadContextToolArgumentError("invalid context continuation cursor")
    read_mode = str(decoded.get("rm") or "source")
    normalized: dict[str, Any] = {
        "version": READ_CONTEXT_CURSOR_VERSION,
        "kind": "read_context",
        "read_mode": read_mode,
        "manifest_id": str(decoded.get("mid") or ""),
        "generation": str(decoded.get("gen") or ""),
        "source_version": str(decoded.get("sv") or ""),
        "token_budget": int(decoded.get("tb", 0)),
        "tokenizer_fingerprint": str(decoded.get("tf") or ""),
        "segment_index": max(0, int(decoded.get("si", 0))),
    }
    if read_mode == "pages":
        normalized["document_id"] = str(decoded.get("did") or "")
        normalized["pages"] = parse_pages_spec(str(decoded.get("pg") or ""))
    else:
        normalized["source_id"] = str(decoded.get("sid") or "")
        normalized["anchor_chunk_id"] = str(decoded.get("ac") or "")
        normalized["expansion"] = str(decoded.get("ex") or "chunk")
    return normalized


def _worst_case_cursor_samples() -> list[dict[str, Any]]:
    realistic_common = {
        "manifest_id": "12345678-1234-5678-9012-123456789abc",
        "generation": "g" * 32,
        "source_version": "s" * 64,
        "tokenizer_fingerprint": "BAAI/bge-m3",
        "token_budget": 8000,
        "segment_index": 4096,
    }
    return [
        {
            **realistic_common,
            "read_mode": "pages",
            "document_id": "d" * 256,
            "pages": list(range(1, MAX_READ_CONTEXT_PAGES_SPAN + 1)),
        },
        {
            **realistic_common,
            "read_mode": "source",
            "source_id": "sec_" + "s" * 240,
            "anchor_chunk_id": "c" * 32,
            "expansion": "section",
        },
        {
            **realistic_common,
            "read_mode": "source",
            "source_id": "tbl_" + "t" * 240,
            "anchor_chunk_id": "c" * 32,
            "expansion": "table",
        },
    ]


def _measure_read_context_cursor_max_length() -> int:
    return max(len(encode_read_context_cursor(**sample)) for sample in _worst_case_cursor_samples())


READ_CONTEXT_CURSOR_MAX_LENGTH = _measure_read_context_cursor_max_length()
