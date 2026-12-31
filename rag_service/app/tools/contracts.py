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


from runtime_protocol.read_context_request import ReadContextRequest  # noqa: E402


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
