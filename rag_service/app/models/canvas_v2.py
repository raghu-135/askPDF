from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

CANVAS_V2_SPEC_VERSION = 2
CanvasAuthoringFormat = Literal["mdx", "tsx"]

MAX_CANVAS_V2_TITLE_CHARS = 160
MAX_CANVAS_V2_SOURCE_CHARS = 500_000
MAX_CANVAS_V2_COMPILED_SCRIPT_CHARS = 2_000_000


class CanvasCitationV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cite_id: str = Field(min_length=1, max_length=128)
    kind: Literal["document", "web", "memory", "conversation"]
    label: str = Field(min_length=1, max_length=160)
    file_hash: Optional[str] = None
    sentence_id: Optional[int] = Field(default=None, ge=0)
    url: Optional[str] = None
    memory_id: Optional[str] = None
    message_id: Optional[str] = None


class CanvasSpecV2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[2] = CANVAS_V2_SPEC_VERSION
    format: CanvasAuthoringFormat
    title: str = Field(min_length=1, max_length=MAX_CANVAS_V2_TITLE_CHARS)
    source: str = Field(min_length=1, max_length=MAX_CANVAS_V2_SOURCE_CHARS)
    compiled_script: str = Field(min_length=1, max_length=MAX_CANVAS_V2_COMPILED_SCRIPT_CHARS)
    citations: list[CanvasCitationV2] = Field(default_factory=list, max_length=200)

    @field_validator("schema_version")
    @classmethod
    def version_is_two(cls, value: int) -> int:
        if value != CANVAS_V2_SPEC_VERSION:
            raise ValueError(f"unsupported schema_version {value}")
        return value


def enrich_canvas_v2_spec_raw(raw: dict[str, Any]) -> dict[str, Any]:
    """Fill compiled_script on API ingest when only source is provided."""
    if int(raw.get("schema_version") or 0) != CANVAS_V2_SPEC_VERSION:
        return raw
    if str(raw.get("compiled_script") or "").strip():
        return raw
    from app.services.canvas_v2_compile import compile_canvas_iframe_script

    fmt = str(raw.get("format") or "")
    source = str(raw.get("source") or "")
    if not fmt or not source.strip():
        return raw
    compiled = compile_canvas_iframe_script(format=fmt, source=source)
    if not compiled.ok or not compiled.compiled_script:
        raise ValueError(compiled.error or "canvas compile failed")
    enriched = dict(raw)
    enriched["compiled_script"] = compiled.compiled_script
    return enriched


def parse_canvas_v2_spec(raw: Any) -> CanvasSpecV2:
    if isinstance(raw, CanvasSpecV2):
        return raw
    if isinstance(raw, dict):
        version = raw.get("schema_version")
        if version == 1:
            raise ValueError("unsupported canvas schema_version 1")
        return CanvasSpecV2.model_validate(raw)
    raise ValueError("canvas payload must be a JSON object")