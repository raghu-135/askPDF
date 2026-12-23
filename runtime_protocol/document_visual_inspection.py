"""Shared document visual prefetch contract for LangGraph and Hermes runtimes."""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping

MAX_PREFETCH_DOCUMENTS = 6
CANVAS_EMIT_TOOL_IDS = frozenset({"research_canvas", "research_canvas_publish", "publish_canvas"})
DOCUMENT_INSPECTION_TOOL_IDS = frozenset({"inspect_document", "document_inspection"})
DOCUMENT_VISUAL_PREFETCH_FAILED = "document_visual_prefetch_failed"
DOCUMENT_VISUAL_INSPECTION_UNAVAILABLE = "document_visual_inspection_unavailable"

RecordStatus = str  # ok | failed | not_ready | forbidden | unavailable


def canvas_emit_enabled(allowed_tool_ids: Iterable[Any] | None) -> bool:
    if not isinstance(allowed_tool_ids, (list, tuple, set, frozenset)):
        return False
    allowed = {str(item) for item in allowed_tool_ids if item}
    return bool(allowed & CANVAS_EMIT_TOOL_IDS)


def document_inspection_enabled(allowed_tool_ids: Iterable[Any] | None) -> bool:
    if not isinstance(allowed_tool_ids, (list, tuple, set, frozenset)):
        return False
    allowed = {str(item) for item in allowed_tool_ids if item}
    return bool(allowed & DOCUMENT_INSPECTION_TOOL_IDS)


def thread_document_ids(documents: Iterable[Any] | None, *, limit: int = MAX_PREFETCH_DOCUMENTS) -> list[str]:
    docs: list[str] = []
    seen: set[str] = set()
    for item in documents or []:
        if not isinstance(item, Mapping):
            continue
        file_hash = str(item.get("file_hash") or item.get("document_id") or "").strip()
        if len(file_hash) != 32 or file_hash in seen:
            continue
        seen.add(file_hash)
        docs.append(file_hash)
        if len(docs) >= limit:
            break
    return docs


def _inspection_outcome_envelope(
    *,
    attempted: bool,
    canvas_emit: bool,
    inspection_enabled: bool,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "attempted": attempted,
        "canvas_emit_enabled": canvas_emit,
        "document_inspection_enabled": inspection_enabled,
        "records": records,
    }


def _normalize_visual_assets(raw_assets: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_assets, list):
        return []
    assets: list[dict[str, Any]] = []
    for entry in raw_assets:
        if not isinstance(entry, Mapping):
            continue
        asset_id = str(entry.get("asset_id") or "").strip()
        if not asset_id:
            continue
        kind = str(entry.get("kind") or "").strip()
        if kind not in {"figure", "table"}:
            continue
        normalized: dict[str, Any] = {
            "asset_id": asset_id,
            "kind": kind,
            "page": entry.get("page"),
            "caption": str(entry.get("caption") or ""),
        }
        bbox = entry.get("bbox")
        if isinstance(bbox, list) and len(bbox) == 4:
            normalized["bbox"] = bbox
        assets.append(normalized)
    return assets


def _failure_record(
    document_id: str,
    *,
    status: RecordStatus,
    message: str,
    code: str = DOCUMENT_VISUAL_PREFETCH_FAILED,
) -> dict[str, Any]:
    return {
        "document_id": document_id,
        "status": status,
        "code": code,
        "message": message,
        "page_count": None,
        "visual_assets": [],
    }


def classify_inspect_document_result(document_id: str, raw: Any) -> dict[str, Any]:
    doc_id = str(document_id or "").strip()
    if not isinstance(raw, Mapping):
        return _failure_record(
            doc_id,
            status="failed",
            message=f"inspect_document failed for {doc_id}: non-object tool result",
        )
    error = raw.get("error") if isinstance(raw.get("error"), Mapping) else {}
    error_code = str(error.get("code") or raw.get("code") or "").strip()
    if error_code == "document_scope_forbidden":
        return _failure_record(
            doc_id,
            status="forbidden",
            message=f"inspect_document failed for {doc_id}: document scope forbidden",
        )
    if raw.get("ok") is not True:
        reason = str(error.get("message") or raw.get("message") or "tool returned ok=false").strip()
        return _failure_record(doc_id, status="failed", message=f"inspect_document failed for {doc_id}: {reason}")
    artifacts = raw.get("artifacts") if isinstance(raw.get("artifacts"), Mapping) else {}
    readiness = str(artifacts.get("readiness") or "").strip()
    content = str(raw.get("content") or "")
    if readiness == "conversion_in_progress" or "conversion is not ready" in content.casefold():
        return _failure_record(
            doc_id,
            status="not_ready",
            message=f"inspect_document failed for {doc_id}: document conversion is not ready",
        )
    if readiness and readiness != "ready":
        return _failure_record(
            doc_id,
            status="not_ready",
            message=f"inspect_document failed for {doc_id}: readiness={readiness}",
        )
    if "visual_assets" not in artifacts or not isinstance(artifacts.get("visual_assets"), list):
        return _failure_record(
            doc_id,
            status="failed",
            message=f"inspect_document failed for {doc_id}: missing visual_assets list",
        )
    return {
        "document_id": doc_id,
        "status": "ok",
        "page_count": artifacts.get("page_count"),
        "visual_assets": _normalize_visual_assets(artifacts.get("visual_assets")),
    }


def unavailable_inspection_record() -> dict[str, Any]:
    return {
        "document_id": "",
        "status": "unavailable",
        "code": DOCUMENT_VISUAL_INSPECTION_UNAVAILABLE,
        "message": "Canvas emit is enabled, but document inspection is not admitted for this run.",
        "page_count": None,
        "visual_assets": [],
    }


def invoke_failure_record(document_id: str, *, reason: str) -> dict[str, Any]:
    doc_id = str(document_id or "").strip()
    return _failure_record(
        doc_id,
        status="failed",
        message=f"inspect_document failed for {doc_id}: {reason}",
    )


def is_completed_prefetch_outcome(value: Any) -> bool:
    return isinstance(value, Mapping) and "attempted" in value and "records" in value


def records_from_outcome(value: Any) -> list[dict[str, Any]]:
    if is_completed_prefetch_outcome(value):
        raw = value.get("records")
        return [dict(item) for item in raw if isinstance(item, Mapping)] if isinstance(raw, list) else []
    if isinstance(value, list):
        return [dict(item) for item in value if isinstance(item, Mapping)]
    return []


def plan_document_visual_prefetch(
    allowed_tool_ids: Iterable[Any] | None,
    documents: Iterable[Any] | None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Return a completed outcome when prefetch should not invoke tools, else None + document ids."""

    canvas_on = canvas_emit_enabled(allowed_tool_ids)
    inspection_on = document_inspection_enabled(allowed_tool_ids)
    document_ids = thread_document_ids(documents)
    if not canvas_on:
        return (
            _inspection_outcome_envelope(
                attempted=False,
                canvas_emit=False,
                inspection_enabled=inspection_on,
                records=[],
            ),
            [],
        )
    if not document_ids:
        return (
            _inspection_outcome_envelope(
                attempted=False,
                canvas_emit=True,
                inspection_enabled=inspection_on,
                records=[],
            ),
            [],
        )
    if not inspection_on:
        return (
            _inspection_outcome_envelope(
                attempted=True,
                canvas_emit=True,
                inspection_enabled=False,
                records=[unavailable_inspection_record()],
            ),
            [],
        )
    return None, document_ids


def finalize_prefetch_outcome(
    *,
    allowed_tool_ids: Iterable[Any] | None,
    documents: Iterable[Any] | None,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return _inspection_outcome_envelope(
        attempted=True,
        canvas_emit=canvas_emit_enabled(allowed_tool_ids),
        inspection_enabled=document_inspection_enabled(allowed_tool_ids),
        records=records,
    )


def format_document_visual_section(records: Any) -> str:
    if is_completed_prefetch_outcome(records):
        items = records_from_outcome(records)
    elif isinstance(records, list):
        items = [dict(item) for item in records if isinstance(item, Mapping)]
    else:
        items = []

    success = [item for item in items if str(item.get("status") or "") == "ok"]
    if not success and not any(str(item.get("status") or "") not in {"", "ok"} for item in items):
        return ""
    lines = [
        "## Document visual assets (inspect_document)",
        "",
        "Use these exact `documentId` (file hash) and `assetId` values in `<PdfFigure />`. Do not invent ids.",
        "",
    ]
    for record in success:
        document_id = str(record.get("document_id") or "").strip()
        if not document_id:
            continue
        assets = record.get("visual_assets") if isinstance(record.get("visual_assets"), list) else []
        preview = {
            "document_id": document_id,
            "page_count": record.get("page_count"),
            "visual_assets": assets[:40],
        }
        lines.append(f"### `{document_id}`")
        lines.append("```json")
        lines.append(json.dumps(preview, ensure_ascii=True, indent=2))
        lines.append("```")
        lines.append("")
    failed_ids = sorted({
        str(item.get("document_id") or "").strip()
        for item in items
        if str(item.get("status") or "") not in {"", "ok"} and str(item.get("document_id") or "").strip()
    })
    if failed_ids:
        lines.append(
            "Visual inspection did not complete for: "
            + ", ".join(f"`{doc_id}`" for doc_id in failed_ids)
            + ". Do not invent PdfFigure asset ids for those documents."
        )
        lines.append("")
    return "\n".join(lines).strip()


def visual_inspection_delivery_gaps(inspection: Any) -> list[str]:
    gaps: list[str] = []
    records = records_from_outcome(inspection)
    unavailable_emitted = False
    for record in records:
        status = str(record.get("status") or "")
        if status == "ok":
            continue
        if status == "unavailable":
            if unavailable_emitted:
                continue
            unavailable_emitted = True
            gaps.append(
                f"{DOCUMENT_VISUAL_INSPECTION_UNAVAILABLE}: Canvas emit is enabled, but document inspection is not admitted for this run."
            )
            continue
        document_id = str(record.get("document_id") or "").strip() or "unknown"
        code = str(record.get("code") or DOCUMENT_VISUAL_PREFETCH_FAILED)
        message = str(record.get("message") or f"Visual inspection failed for {document_id}")
        gaps.append(f"{code}: Visual inspection failed for {document_id} ({status}): {message}")
    return gaps


def visual_inspection_warnings(inspection: Any) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    unavailable_emitted = False
    for record in records_from_outcome(inspection):
        status = str(record.get("status") or "")
        if status == "ok":
            continue
        if status == "unavailable":
            if unavailable_emitted:
                continue
            unavailable_emitted = True
            message = str(record.get("message") or "Canvas emit is enabled, but document inspection is not admitted for this run.")
            warnings.append({
                "code": DOCUMENT_VISUAL_INSPECTION_UNAVAILABLE,
                "message": message,
                "details": {"status": "unavailable"},
            })
            continue
        document_id = str(record.get("document_id") or "").strip() or "unknown"
        code = str(record.get("code") or DOCUMENT_VISUAL_PREFETCH_FAILED)
        message = str(record.get("message") or f"Visual inspection failed for {document_id}")
        warnings.append({
            "code": code,
            "message": message,
            "details": {"document_id": document_id, "status": status or "failed"},
        })
    return warnings


def append_visual_quality_signals(
    result_or_inspection: Any,
    gaps: list[str],
    warnings: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    if isinstance(result_or_inspection, Mapping) and "document_visual_inspection" in result_or_inspection:
        inspection = result_or_inspection.get("document_visual_inspection")
    else:
        inspection = result_or_inspection
    extra_gaps = visual_inspection_delivery_gaps(inspection)
    extra_warnings = visual_inspection_warnings(inspection)
    merged_gaps = list(dict.fromkeys([*(gaps or []), *extra_gaps]))
    seen: set[str] = set()
    merged_warnings: list[dict[str, Any]] = []
    for item in [*warnings, *extra_warnings]:
        if not isinstance(item, Mapping):
            continue
        identity = json.dumps(item, sort_keys=True, separators=(",", ":"), default=str)
        if identity in seen:
            continue
        seen.add(identity)
        merged_warnings.append(dict(item))
    return merged_gaps, merged_warnings