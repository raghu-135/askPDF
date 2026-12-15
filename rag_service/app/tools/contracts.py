"""Framework-neutral request and service contracts for first-party tools."""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, field_validator

from app.agent.tool_contract import ToolResult
from app.tools.context import ToolInvocationContext


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)


class InternetSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    reason: str = Field(default="Verify current external information", max_length=500)


class DocumentSearchRequest(QueryRequest):
    max_results: int = Field(default=10, ge=1, le=30)


class DocumentFilter(BaseModel):
    source_types: list[str] = Field(default_factory=list, max_length=10)
    tags: list[str] = Field(default_factory=list, max_length=20)
    pages: list[int] = Field(default_factory=list, max_length=100)


class SearchKnowledgeRequest(QueryRequest):
    level: Literal["document", "section", "chunk"] = "chunk"
    document_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    section_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    filters: DocumentFilter = Field(default_factory=DocumentFilter)
    max_results: int = Field(default=10, ge=1, le=30)


class InspectDocumentRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    section_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    cursor: str | None = Field(default=None, max_length=512)
    page_size: int = Field(default=50, ge=1, le=200)

    @field_validator("cursor", mode="before")
    @classmethod
    def _coerce_cursor(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            if stripped.isdigit():
                from app.tools.retrieval_knowledge import _cursor
                return _cursor(max(0, int(stripped)))
            return stripped
        if isinstance(value, int):
            from app.tools.retrieval_knowledge import _cursor
            return _cursor(max(0, int(value)))
        return value


def _normalize_read_context_expansion(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    key = value.strip().lower()
    aliases = {
        "expand": "section",
        "expanded": "section",
        "full": "section",
        "long": "section",
        "tables": "table",
    }
    return aliases.get(key, value)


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


def _coerce_read_context_cursor(value: Any) -> Any:
    """Drop inspect-document offsets and mistaken parameter names; only v2 read_context cursors continue."""
    if value is None:
        return None
    if isinstance(value, int):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if stripped.casefold() in _READ_CONTEXT_CURSOR_PARAM_NAMES:
            return None
        if stripped.isdigit():
            return None
        try:
            from app.tools.retrieval_knowledge import _context_cursor_payload

            _context_cursor_payload(stripped)
        except ValueError:
            return None
        return stripped
    return None


class ReadPagesRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    page_start: int = Field(ge=1, le=10_000)
    page_end: int = Field(ge=1, le=10_000)
    char_budget: int = Field(default=24_000, ge=1_000, le=48_000)
    cursor: str | None = Field(default=None, max_length=512)

    @field_validator("cursor", mode="before")
    @classmethod
    def _coerce_read_pages_cursor(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped or stripped.isdigit():
                return None if not stripped else None
        return value


class ReadContextRequest(BaseModel):
    source_id: str = Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    expansion: Literal["chunk", "section", "table"] = "chunk"
    token_budget: int = Field(default=2000, ge=1, le=8000)
    cursor: str | None = Field(default=None, max_length=512)

    @field_validator("cursor", mode="before")
    @classmethod
    def _coerce_cursor(cls, value: Any) -> Any:
        return _coerce_read_context_cursor(value)

    @field_validator("expansion", mode="before")
    @classmethod
    def _coerce_expansion(cls, value: Any) -> Any:
        return _normalize_read_context_expansion(value)


class TimelineRequest(QueryRequest):
    sources: Literal["all", "conversation", "documents", "web_cache"] = "all"
    order: Literal["relevance", "oldest", "newest"] = "relevance"
    max_results: int = Field(default=10, ge=1, le=30)


class EmptyRequest(BaseModel):
    pass


class BrowserNavigateRequest(BaseModel):
    url: str = Field(min_length=1, max_length=4000)


class BrowserActRequest(BaseModel):
    action: Literal["click", "type", "scroll", "key"]
    coordinate: list[int] | None = Field(default=None, min_length=2, max_length=2)
    text: str | None = Field(default=None, max_length=4000)
    scroll_direction: Literal["up", "down", "left", "right"] | None = None
    scroll_amount: int | None = Field(default=None, ge=1, le=50)
    duration: float | None = Field(default=None, ge=0, le=30)


class EmptyBrowserRequest(BaseModel):
    pass


class ToolServices(Protocol):
    """Dependency seam; concrete services are supplied by the application."""

    async def get_thread_shape(self, thread_id: str) -> dict[str, Any]: ...


Handler = Any
ToolHandler = Any

__all__ = [
    "DocumentSearchRequest", "EmptyRequest",
    "DocumentFilter", "InspectDocumentRequest", "ReadPagesRequest", "ReadContextRequest", "SearchKnowledgeRequest",
    "QueryRequest", "TimelineRequest", "InternetSearchRequest",
    "BrowserNavigateRequest", "BrowserActRequest", "EmptyBrowserRequest",
    "ToolHandler", "ToolInvocationContext",
    "ToolResult", "ToolServices",
]
