"""Prefetch inspect_document visual metadata for canvas synthesis prompts."""

from __future__ import annotations

import json
import time
from typing import Any, Mapping

from langchain_core.runnables import RunnableConfig

from langgraph_runtime.workflows.enums import ToolName
from langgraph_runtime.workflows.runtime_invocation import invoke_tool_for_node, tool_config_for_node
from langgraph_runtime.workflows.state import RouterRagState
from runtime_protocol.document_visual_inspection import (
    MAX_PREFETCH_DOCUMENTS,
    classify_inspect_document_result,
    finalize_prefetch_outcome,
    format_document_visual_section,
    invoke_failure_record,
    is_completed_prefetch_outcome,
    plan_document_visual_prefetch,
    thread_document_ids as collect_thread_document_ids,
    visual_inspection_delivery_gaps,
    visual_inspection_warnings,
)


def _merge_visual_quality_signals(state: RouterRagState, outcome: Mapping[str, Any]) -> None:
    gaps = list(dict.fromkeys([
        *(str(value) for value in state.get("task_result_gaps") or [] if str(value).strip()),
        *visual_inspection_delivery_gaps(outcome),
    ]))
    warnings = [dict(item) for item in state.get("task_result_warnings") or [] if isinstance(item, Mapping)]
    seen = {json.dumps(item, sort_keys=True, separators=(",", ":"), default=str) for item in warnings}
    for item in visual_inspection_warnings(outcome):
        identity = json.dumps(item, sort_keys=True, separators=(",", ":"), default=str)
        if identity in seen:
            continue
        seen.add(identity)
        warnings.append(item)
    state["task_result_gaps"] = gaps
    state["task_result_warnings"] = warnings


def thread_document_ids(state: Mapping[str, Any], *, limit: int = MAX_PREFETCH_DOCUMENTS) -> list[str]:
    bundle = state.get("pre_fetch_bundle") if isinstance(state.get("pre_fetch_bundle"), Mapping) else {}
    doc_rows: list[Mapping[str, Any]] = []
    for item in bundle.get("documents") or []:
        if isinstance(item, Mapping):
            doc_rows.append(item)
    for source in state.get("document_sources") or []:
        if isinstance(source, Mapping):
            doc_rows.append(source)
    return collect_thread_document_ids(doc_rows, limit=limit)


def visual_prefetch_graph_update(state: Mapping[str, Any]) -> dict[str, Any]:
    """State keys LangGraph must return from a node (undeclared in-place writes are dropped)."""

    update: dict[str, Any] = {}
    inspection = state.get("document_visual_inspection")
    if is_completed_prefetch_outcome(inspection):
        update["document_visual_inspection"] = dict(inspection)
    gaps = [str(value) for value in state.get("task_result_gaps") or [] if str(value).strip()]
    warnings = [dict(item) for item in state.get("task_result_warnings") or [] if isinstance(item, Mapping)]
    if gaps:
        update["task_result_gaps"] = gaps
    if warnings:
        update["task_result_warnings"] = warnings
    return update


def document_visual_section_from_state(state: Mapping[str, Any]) -> str:
    cached = state.get("document_visual_inspection")
    if cached is None:
        return ""
    return format_document_visual_section(cached)


async def ensure_canvas_document_visuals_in_state(
    state: RouterRagState,
    config: RunnableConfig,
    *,
    node: str,
) -> None:
    """Mutate state with inspect_document metadata when canvas synthesis may use PdfFigure."""

    if is_completed_prefetch_outcome(state.get("document_visual_inspection")):
        return

    doc_rows: list[Mapping[str, Any]] = []
    bundle = state.get("pre_fetch_bundle") if isinstance(state.get("pre_fetch_bundle"), Mapping) else {}
    for item in bundle.get("documents") or []:
        if isinstance(item, Mapping):
            doc_rows.append(item)
    for source in state.get("document_sources") or []:
        if isinstance(source, Mapping):
            doc_rows.append(source)

    planned, document_ids = plan_document_visual_prefetch(state.get("allowed_tool_ids"), doc_rows)
    if planned is not None:
        state["document_visual_inspection"] = planned
        _merge_visual_quality_signals(state, planned)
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
        except Exception as exc:
            records.append(invoke_failure_record(document_id, reason=str(exc)))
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
        except Exception as exc:
            records.append(invoke_failure_record(document_id, reason=str(exc)))
            continue
        records.append(classify_inspect_document_result(document_id, raw))

    outcome = finalize_prefetch_outcome(
        allowed_tool_ids=state.get("allowed_tool_ids"),
        documents=doc_rows,
        records=records,
    )
    state["document_visual_inspection"] = outcome
    _merge_visual_quality_signals(state, outcome)