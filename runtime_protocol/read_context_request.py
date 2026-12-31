"""Shared read_context argument contract for MCP server and LangGraph clients."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from runtime_protocol.read_context_pages import parse_pages_spec


class ReadContextRequest(BaseModel):
    source_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
    document_id: str | None = Field(default=None, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    pages: str | int | list[int] | None = None
    expansion: Literal["chunk", "section", "table"] = "chunk"
    token_budget: int = Field(default=2000, ge=1, le=8000)
    cursor: str | None = Field(default=None, max_length=512)

    @field_validator("source_id", mode="before")
    @classmethod
    def _strip_source_id(cls, value: Any) -> Any:
        if value is None:
            return None
        stripped = str(value).strip()
        return stripped or None

    @model_validator(mode="after")
    def _exactly_one_read_target(self) -> "ReadContextRequest":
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