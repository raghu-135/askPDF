from __future__ import annotations

import os


def canvas_repair_model_name(thread_model: str | None = None) -> str:
    """Model name hook retained for research_canvas compile tooling (no separate repair LLM)."""

    explicit = str(os.environ.get("ASKPDF_CANVAS_REPAIR_MODEL", "") or "").strip()
    if explicit:
        return explicit
    if thread_model and str(thread_model).strip():
        return str(thread_model).strip()
    return str(os.environ.get("OPENAI_MODEL", "gpt-4o-mini")).strip() or "gpt-4o-mini"