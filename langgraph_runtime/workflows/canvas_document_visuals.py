"""Prefetch inspect_document visual metadata for canvas synthesis prompts."""

from __future__ import annotations

import json
import time
from typing import Any, Mapping

from langchain_core.runnables import RunnableConfig

from langgraph_runtime.agent.canvas_v2_authoring import canvas_emit_enabled
from langgraph_runtime.workflows.enums import ToolContractId, ToolName
from langgraph_runtime.workflows.runtime_invocation import invoke_tool_for_node, tool_config_for_node
from langgraph_runtime.workflows.state import RouterRagState

_MAX_DOCUMENTS = 6


def document_inspection_enabled(state: Mapping[str, Any]) -> bool:
    allowed = state.get("allowed_tool_ids")
    if not isinstance(allowed, list):
        return False
    allowed_ids = {str(item) for item in allowed if item}
    return ToolContractId.DOCUMENT_INSPECTION.value in allowed_ids


def thread_document_ids(state: Mapping[str, Any], *, limit: int = _MAX_DOCUMENTS) -> list[str]:
    bundle = state.get("pre_fetch_bundle") if isinstance(state.get("pre_fetch_bundle"), Mapping) else {}
    docs: list[str] = []
    seen: set[str] = set()
    for item in bundle.get("documents") or []:
        if not isinstance(item, Mapping):
            continue
        file_hash = str(item.get("file_hash") or "").strip()
        if len(file_hash) != 32 or file_hash in seen:
            continue
        seen.add(file_hash)
        docs.append(file_hash)
        if len(docs) >= limit:
            return docs
    for source in state.get("document_sources") or []:
        if not isinstance(source, Mapping):
            continue
        file_hash = str(source.get("file_hash") or "").strip()
        if len(file_hash) != 32 or file_hash in seen:
            continue
        seen.add(file_hash)
        docs.append(file_hash)
        if len(docs) >= limit:
            break
    return docs


def format_document_visual_section(records: list[Mapping[str, Any]]) -> str:
    if not records:
        return ""
    lines = [
        "## Document visual assets (inspect_document)",
        "",
        "Use these exact `documentId` (file hash) and `assetId` values in `<PdfFigure />`. Do not invent ids.",
        "",
    ]
    for record in records:
        document_id = str(record.get("document_id") or "").strip()
        if not document_id:
            continue
        page_count = record.get("page_count")
        assets = record.get("visual_assets") if isinstance(record.get("visual_assets"), list) else []
        preview = {
            "document_id": document_id,
            "page_count": page_count,
            "visual_assets": assets[:40],
        }
        lines.append(f"### `{document_id}`")
        lines.append("```json")
        lines.append(json.dumps(preview, ensure_ascii=True, indent=2))
        lines.append("```")
        lines.append("")
    return "\n".join(lines).strip()


def document_visual_section_from_state(state: Mapping[str, Any]) -> str:
    cached = state.get("document_visual_inspection")
    if not isinstance(cached, list) or not cached:
        return ""
    records = [item for item in cached if isinstance(item, Mapping)]
    return format_document_visual_section(records)


async def ensure_canvas_document_visuals_in_state(
    state: RouterRagState,
    config: RunnableConfig,
    *,
    node: str,
) -> None:
    """Mutate state with inspect_document metadata when canvas synthesis may use PdfFigure."""

    if state.get("document_visual_inspection") is not None:
        return
    if not canvas_emit_enabled(state.get("allowed_tool_ids")):
        state["document_visual_inspection"] = []
        return
    if not document_inspection_enabled(state):
        state["document_visual_inspection"] = []
        return
    document_ids = thread_document_ids(state)
    if not document_ids:
        state["document_visual_inspection"] = []
        return

    records: list[dict[str, Any]] = []
    started = time.perf_counter()
    for document_id in document_ids:
        try:
            tool_runtime = tool_config_for_node(
                state,
                config,
                caller_node=node,
                tool_name=ToolName.INSPECT_DOCUMENT.value,
                started=started,
            )
        except Exception:
            continue
        try:
            raw = await invoke_tool_for_node(
                ToolName.INSPECT_DOCUMENT.value,
                {"document_id": document_id},
                state=state,
                config=tool_runtime,
                node=node,
                started=started,
            )
        except Exception:
            continue
        if not isinstance(raw, Mapping) or not raw.get("ok", True):
            continue
        artifacts = raw.get("artifacts") if isinstance(raw.get("artifacts"), Mapping) else {}
        visual_assets = artifacts.get("visual_assets")
        records.append(
            {
                "document_id": document_id,
                "page_count": artifacts.get("page_count"),
                "visual_assets": visual_assets if isinstance(visual_assets, list) else [],
            }
        )
    state["document_visual_inspection"] = records