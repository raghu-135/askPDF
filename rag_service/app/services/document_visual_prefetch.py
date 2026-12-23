"""Control-plane document visual prefetch for Hermes and other non-LangGraph callers."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

from app.tools.context import ToolInvocationContext
from app.tools.contracts import InspectDocumentRequest
from app.tools.retrieval_knowledge import inspect_document
from runtime_protocol.document_visual_inspection import (
    classify_inspect_document_result,
    finalize_prefetch_outcome,
    invoke_failure_record,
    plan_document_visual_prefetch,
)
from runtime_protocol.tool_contract import normalize_tool_result


async def prefetch_document_visual_inspection(
    *,
    allowed_tool_ids: Iterable[Any] | None,
    documents: Iterable[Any] | None,
    context: ToolInvocationContext,
) -> dict[str, Any]:
    planned, document_ids = plan_document_visual_prefetch(allowed_tool_ids, documents)
    if planned is not None:
        return planned

    records: list[dict[str, Any]] = []
    for document_id in document_ids:
        try:
            raw_result = await inspect_document(
                InspectDocumentRequest(document_id=document_id),
                context,
            )
            normalized = normalize_tool_result(raw_result.to_json(), tool_name="inspect_document")
        except Exception as exc:
            records.append(invoke_failure_record(document_id, reason=str(exc)))
            continue
        records.append(classify_inspect_document_result(document_id, normalized))
    return finalize_prefetch_outcome(
        allowed_tool_ids=allowed_tool_ids,
        documents=documents,
        records=records,
    )


async def prefetch_document_visual_inspection_for_context(
    *,
    allowed_tool_ids: Iterable[Any] | None,
    task_context: Mapping[str, Any],
    context: ToolInvocationContext,
) -> dict[str, Any]:
    documents = task_context.get("documents")
    if not isinstance(documents, list):
        documents = []
    return await prefetch_document_visual_inspection(
        allowed_tool_ids=allowed_tool_ids,
        documents=documents,
        context=context,
    )