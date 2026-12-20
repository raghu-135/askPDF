"""Framework-neutral request and service contracts for first-party tools."""

from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field, field_validator, model_validator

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


class ViewPdfPageRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    asset_id: str | None = Field(default=None, max_length=256)
    page: int | None = Field(default=None, ge=1, le=10_000)
    region: str | None = Field(default=None, max_length=128)
    dpi: int | None = Field(default=None, ge=72, le=200)

    @model_validator(mode="after")
    def _require_page_or_asset(self) -> "ViewPdfPageRequest":
        if not self.asset_id and self.page is None:
            raise ValueError("page is required when asset_id is omitted")
        return self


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


class ReadContextRequest(BaseModel):
    source_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    document_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    pages: str | int | list[int] | None = None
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

    @field_validator("source_id", mode="before")
    @classmethod
    def _strip_source_id(cls, value: Any) -> Any:
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped or None

    @model_validator(mode="after")
    def _exactly_one_read_target(self):
        from runtime_protocol.read_context_pages import parse_pages_spec

        has_source = bool(self.source_id)
        page_list: list[int] = []
        if self.pages is not None and self.pages != "" and self.pages != []:
            page_list = parse_pages_spec(self.pages)
        has_pages = bool(page_list)
        if has_source and has_pages:
            raise ValueError("Provide exactly one of source_id or pages, not both")
        if not has_source and not has_pages:
            raise ValueError("Provide exactly one of source_id or pages")
        if has_pages and not self.document_id:
            raise ValueError("document_id is required when pages is set")
        if has_pages and len(page_list) > 50:
            raise ValueError("pages may span at most 50 page numbers")
        return self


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
    "DocumentFilter", "InspectDocumentRequest", "ReadContextRequest", "SearchKnowledgeRequest",
    "QueryRequest", "TimelineRequest", "InternetSearchRequest",
    "BrowserNavigateRequest", "BrowserActRequest", "EmptyBrowserRequest",
    "ToolHandler", "ToolInvocationContext",
    "ToolResult", "ToolServices",
]
