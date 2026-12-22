from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from app.models.canvas_v2 import CanvasSpecV2

RESEARCH_CANVAS_ARTIFACT_KIND = "research_canvas"
RESEARCH_CANVAS_MEDIA_TYPE = "application/vnd.askpdf.canvas+json"


class CanvasModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CanvasCreateRequest(CanvasModel):
    spec: CanvasSpecV2
    chat_turn_id: Optional[str] = Field(default=None, max_length=64)
    supersedes_id: Optional[str] = Field(default=None, max_length=64)
    idempotency_key: Optional[str] = Field(default=None, min_length=8, max_length=128)