"""Shared read_context argument contract for MCP server and LangGraph clients."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from runtime_protocol.read_context_pages import parse_pages_spec
from runtime_protocol.read_context_cursor import (
    READ_CONTEXT_CURSOR_MAX_LENGTH,
    decode_read_context_cursor,
    format_pages_compact,
)

_READ_CONTEXT_CURSOR_PARAM_NAMES = frozenset({
    "cursor",
    "page_size",
    "start",
    "offset",
    "limit",
    "token_budget",
    "source_id",
    "expansion",
    "section",
    "chunk",
    "table",
})


def _validate_read_context_cursor(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("cursor must be a non-empty continuation token")
    if stripped.casefold() in _READ_CONTEXT_CURSOR_PARAM_NAMES:
        raise ValueError("cursor must be a read_context continuation token, not a parameter name")
    if stripped.isdigit():
        raise ValueError("cursor must be a read_context continuation token, not a numeric offset")
    if len(stripped) > READ_CONTEXT_CURSOR_MAX_LENGTH:
        raise ValueError("cursor exceeds the read_context continuation token limit")
    return stripped


class ReadContextRequest(BaseModel):
    source_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    document_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    pages: str | int | list[int] | None = None
    expansion: Literal["chunk", "section", "table"] = "chunk"
    token_budget: int = Field(default=2000, ge=1, le=8000)
    cursor: str | None = Field(default=None, max_length=READ_CONTEXT_CURSOR_MAX_LENGTH)

    @field_validator("cursor", mode="before")
    @classmethod
    def _validate_cursor(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, int):
            raise ValueError("cursor must be a read_context continuation token")
        if isinstance(value, str):
            return _validate_read_context_cursor(value)
        raise ValueError("cursor must be a string continuation token")

    @field_validator("source_id", mode="before")
    @classmethod
    def _strip_source_id(cls, value: Any) -> Any:
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped or None

    @model_validator(mode="after")
    def _exactly_one_read_target(self) -> "ReadContextRequest":
        has_cursor = bool(self.cursor)
        has_source = bool(self.source_id)
        page_list: list[int] = []
        if self.pages is not None and self.pages != "" and self.pages != []:
            page_list = parse_pages_spec(self.pages)
        has_pages = bool(page_list)
        has_document = bool(str(self.document_id or "").strip())
        if has_cursor and (has_source or has_pages or has_document):
            raise ValueError(
                "When continuing with cursor, pass only cursor (and optional token_budget). "
                "Do not combine cursor with source_id, document_id, or pages."
            )
        if has_cursor:
            return self
        if has_source and has_pages:
            raise ValueError("Provide exactly one of source_id or pages, not both")
        if not has_source and not has_pages:
            raise ValueError("Provide exactly one of source_id, pages, or cursor")
        if has_pages and not self.document_id:
            raise ValueError("document_id is required when pages is set")
        if has_pages and len(page_list) > 50:
            raise ValueError("pages may span at most 50 page numbers")
        return self


def split_read_context_continuation(
    request: ReadContextRequest,
) -> tuple[ReadContextRequest, str | None]:
    """Expand a cursor-only request into target fields; keep the cursor for segment offset."""

    if not request.cursor:
        return request, None
    if request.source_id or request.pages not in (None, "", []) or request.document_id:
        return request, request.cursor
    payload = decode_read_context_cursor(request.cursor)
    token_budget = int(request.token_budget)
    read_mode = str(payload.get("read_mode") or "source")
    if read_mode == "pages":
        page_list = list(payload.get("pages") or [])
        return (
            ReadContextRequest(
                document_id=str(payload.get("document_id") or ""),
                pages=format_pages_compact(page_list) if page_list else "",
                token_budget=token_budget,
            ),
            request.cursor,
        )
    expansion = str(payload.get("expansion") or "chunk")
    anchor = str(payload.get("anchor_chunk_id") or "")
    return (
        ReadContextRequest(
            source_id=anchor,
            expansion=expansion,  # type: ignore[arg-type]
            token_budget=token_budget,
        ),
        request.cursor,
    )


READ_CONTEXT_CONTINUATION_TOOL_HINT = (
    "When a prior read_context result includes a continuation token, call read_context again with "
    'only {"cursor": "<exact continuation value>"} plus optional token_budget. '
    "Do not pass source_id, document_id, or pages with cursor."
)
