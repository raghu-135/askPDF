"""Prompt-only canvas v2 authoring hints when research_canvas is admitted."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from app.prompts.loaders import load_prompt


CANVAS_PUBLISH_TOOL_IDS = frozenset({"research_canvas_publish"})


def canvas_emit_enabled(allowed_tool_ids: Iterable[Any] | None) -> bool:
    if not isinstance(allowed_tool_ids, (list, tuple, set, frozenset)):
        return False
    allowed = {str(item) for item in allowed_tool_ids if item}
    return bool(allowed & CANVAS_PUBLISH_TOOL_IDS)


def canvas_v2_authoring_markdown() -> str:
    return load_prompt("product_orchestration/canvas_v2_authoring.md").strip()


def canvas_layout_skills_section(allowed_tool_ids: Iterable[Any] | None) -> str:
    if not canvas_emit_enabled(allowed_tool_ids):
        return ""
    return canvas_v2_authoring_markdown()


def apply_canvas_layout_skills(config: Mapping[str, Any] | None) -> dict[str, Any]:
    updated = dict(config or {})
    if not canvas_emit_enabled(updated.get("allowed_tool_ids")):
        return updated
    prompt = str(updated.get("system_prompt") or "").strip()
    body = canvas_v2_authoring_markdown()
    if body and body not in prompt:
        updated["system_prompt"] = f"{prompt}\n\n{body}".strip() if prompt else body
    return updated