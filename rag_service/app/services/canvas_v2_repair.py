from __future__ import annotations

import os
import re

from langchain_core.messages import HumanMessage, SystemMessage

from app.models.llm_server_client import get_llm
from app.prompts.loaders import load_prompt

_REPAIR_PROMPT = load_prompt("product_orchestration/canvas_v2_repair.md").strip()
_MDX_REGEN_PROMPT = load_prompt("product_orchestration/canvas_v2_tsx_to_mdx.md").strip()
_FENCE_RE = re.compile(r"^```(?:mdx|tsx|markdown)?\s*\n?", re.IGNORECASE)


def canvas_repair_model_name(thread_model: str | None = None) -> str:
    explicit = str(os.environ.get("ASKPDF_CANVAS_REPAIR_MODEL", "") or "").strip()
    if explicit:
        return explicit
    if thread_model and str(thread_model).strip():
        return str(thread_model).strip()
    return str(os.environ.get("OPENAI_MODEL", "gpt-4o-mini")).strip() or "gpt-4o-mini"


def _strip_model_fences(text: str) -> str:
    body = str(text or "").strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[-1]
        if body.rstrip().endswith("```"):
            body = body.rstrip()[:-3]
    body = _FENCE_RE.sub("", body)
    return body.strip()


async def repair_canvas_source_via_llm(
    *,
    format: str,
    source: str,
    errors: list[str],
    model_name: str,
    allowed_cite_ids: set[str],
) -> str | None:
    if not errors:
        return None
    llm = get_llm(model_name, temperature=0)
    human = (
        f"Format: {format}\n"
        f"Allowed cite ids: {', '.join(sorted(allowed_cite_ids))}\n"
        f"Validation errors:\n- " + "\n- ".join(errors) + "\n\n"
        f"Source to repair:\n{source}"
    )
    response = await llm.ainvoke(
        [SystemMessage(content=_REPAIR_PROMPT), HumanMessage(content=human)],
    )
    repaired = _strip_model_fences(getattr(response, "content", str(response)))
    return repaired if repaired.strip() else None


async def regenerate_canvas_mdx_via_llm(
    *,
    title: str,
    tsx_source: str,
    errors: list[str],
    model_name: str,
    allowed_cite_ids: set[str],
) -> str | None:
    llm = get_llm(model_name, temperature=0)
    human = (
        f"Title: {title}\n"
        f"Allowed cite ids: {', '.join(sorted(allowed_cite_ids))}\n"
        f"TSX validation errors:\n- " + "\n- ".join(errors or ["TSX could not be validated"]) + "\n\n"
        f"Failed TSX source:\n{tsx_source}"
    )
    response = await llm.ainvoke(
        [SystemMessage(content=_MDX_REGEN_PROMPT), HumanMessage(content=human)],
    )
    body = _strip_model_fences(getattr(response, "content", str(response)))
    return body if body.strip() else None