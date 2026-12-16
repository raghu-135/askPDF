from __future__ import annotations

import os

from typing import Literal

CanvasAuthoringFormat = Literal["mdx", "tsx"]


def default_canvas_format() -> CanvasAuthoringFormat:
    raw = str(os.environ.get("ASKPDF_CANVAS_FORMAT", "mdx") or "mdx").strip().lower()
    if raw == "tsx":
        return "tsx"
    return "mdx"


def normalize_canvas_format(value: str | None) -> CanvasAuthoringFormat:
    raw = str(value or "").strip().lower()
    if raw == "tsx":
        return "tsx"
    if raw == "mdx":
        return "mdx"
    return default_canvas_format()