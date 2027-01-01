"""Shared read_context argument contract for MCP server and LangGraph clients."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from runtime_protocol.mcp_tool_errors import ReadContextToolArgumentError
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

_READ_CONTEXT_DEFAULT_TOKEN_BUDGET = 2000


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


READ_CONTEXT_CONTINUATION_TOOL_HINT = (
    'When output was truncated, call read_context again with only '
    '{"cursor": "<exact continuation value from artifacts.continuation>"}. '
    "Do not pass source_id, document_id, pages, expansion, or token_budget with cursor."
)


def read_context_continuation_json_example(cursor: str = "<continuation>") -> str:
    return json.dumps({"cursor": cursor}, ensure_ascii=True)


def read_context_registry_default_prompt() -> str:
    return (
        "Provide exactly one target: source_id (from search_knowledge) with optional expansion=chunk|section|table, "
        "OR document_id with pages (e.g. \"8-10\" or [8,9,10]) for page-specific reading—do not pass both. "
        "Set token_budget explicitly when you need a non-default budget. "
        + READ_CONTEXT_CONTINUATION_TOOL_HINT
        + " Prefer pages mode for paragraph-by-page work instead of search_knowledge."
    )


def read_context_continuation_notice(
    *,
    token_budget: int,
    next_cursor: str,
    read_mode: Literal["pages", "source"],
) -> str:
    prefix = f"\n\n[Response truncated at {token_budget} tokens"
    if read_mode == "pages":
        prefix += ". "
    else:
        prefix += " or transport limits. "
    return (
        prefix
        + READ_CONTEXT_CONTINUATION_TOOL_HINT
        + f" Continuation: {read_context_continuation_json_example(next_cursor)}.]"
    )


class ReadContextToolArguments(BaseModel):
    """Wire arguments from models/MCP. No server defaults are applied here."""

    source_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    document_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    pages: str | int | list[int] | None = None
    expansion: Literal["chunk", "section", "table"] | None = None
    token_budget: int | None = Field(default=None, ge=1, le=8000)
    cursor: str | None = Field(default=None, max_length=READ_CONTEXT_CURSOR_MAX_LENGTH)

    @field_validator("cursor", mode="before")
    @classmethod
    def _validate_cursor(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, int):
            raise ValueError("cursor must be a read_context continuation token")
        if isinstance(value, str):
            if value != value.strip():
                raise ValueError("cursor must not include leading or trailing whitespace")
            return _validate_read_context_cursor(value)
        raise ValueError("cursor must be a string continuation token")

    @field_validator("source_id", mode="before")
    @classmethod
    def _reject_noncanonical_source_id(cls, value: Any) -> Any:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("source_id must be a string")
        if value != value.strip():
            raise ValueError("source_id must not include leading or trailing whitespace")
        return value or None

    @model_validator(mode="after")
    def _exactly_one_read_target(self) -> "ReadContextToolArguments":
        has_cursor = bool(self.cursor)
        has_source = bool(self.source_id)
        page_list: list[int] = []
        if self.pages is not None and self.pages != "" and self.pages != []:
            page_list = parse_pages_spec(self.pages)
        has_pages = bool(page_list)
        has_document = bool(str(self.document_id or "").strip())
        if has_cursor:
            extra_fields = []
            if has_source:
                extra_fields.append("source_id")
            if has_document:
                extra_fields.append("document_id")
            if has_pages:
                extra_fields.append("pages")
            if self.expansion is not None:
                extra_fields.append("expansion")
            if self.token_budget is not None:
                extra_fields.append("token_budget")
            if extra_fields:
                extras = ", ".join(extra_fields)
                raise ValueError(
                    'When continuing with cursor, pass only {"cursor": "<continuation>"}. '
                    f"Remove extra field(s): {extras}."
                )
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


class ReadContextRequest(BaseModel):
    """Materialized read target used by the server after cursor expansion and defaults."""

    source_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    document_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    pages: str | int | list[int] | None = None
    expansion: Literal["chunk", "section", "table"] = "chunk"
    token_budget: int = Field(ge=1, le=8000)


def materialize_read_context_request(
    arguments: ReadContextToolArguments,
) -> tuple[ReadContextRequest, str | None]:
    if arguments.cursor:
        payload = decode_read_context_cursor(arguments.cursor)
        read_mode = str(payload.get("read_mode") or "source")
        token_budget = int(payload.get("token_budget") or 0)
        if token_budget < 1 or token_budget > 8000:
            raise ReadContextToolArgumentError("invalid continuation cursor")
        if read_mode == "pages":
            page_list = list(payload.get("pages") or [])
            return (
                ReadContextRequest(
                    document_id=str(payload.get("document_id") or ""),
                    pages=format_pages_compact(page_list) if page_list else "",
                    token_budget=token_budget,
                    expansion="chunk",
                ),
                arguments.cursor,
            )
        source_id = str(payload.get("source_id") or "")
        expansion = str(payload.get("expansion") or "chunk")
        if expansion not in {"chunk", "section", "table"}:
            raise ReadContextToolArgumentError("invalid continuation cursor")
        return (
            ReadContextRequest(
                source_id=source_id,
                expansion=expansion,  # type: ignore[arg-type]
                token_budget=token_budget,
            ),
            arguments.cursor,
        )
    token_budget = (
        int(arguments.token_budget)
        if arguments.token_budget is not None
        else _READ_CONTEXT_DEFAULT_TOKEN_BUDGET
    )
    expansion = arguments.expansion if arguments.expansion is not None else "chunk"
    return (
        ReadContextRequest(
            source_id=arguments.source_id,
            document_id=arguments.document_id,
            pages=arguments.pages,
            expansion=expansion,
            token_budget=token_budget,
        ),
        None,
    )

