"""Deep-research gap helpers (delivery state only; gaps are model-authored)."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

def gap_display_line(entry: Any) -> str:
    if isinstance(entry, str):
        return entry.strip()
    if isinstance(entry, Mapping):
        for key in ("message", "summary", "text", "description"):
            raw = entry.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        code = str(entry.get("code") or "").strip()
        if code:
            return code.replace("_", " ")
    return str(entry or "").strip()


def deep_research_canvas_required(result: Mapping[str, Any]) -> bool:
    workflow_id = str(result.get("workflow_id") or "")
    if workflow_id == "deep_research_agent":
        return True
    definition_id = str(result.get("definition_id") or "")
    return definition_id.endswith("deep_research_agent") or definition_id == "deep_research_agent"


_RESEARCH_CANVAS_UNPUBLISHED_GAP_PREFIX = "research_canvas_unpublished"
_CANVAS_PUBLISH_FAILURE_WARNING_CODES = frozenset(
    {"research_canvas_publish_failed", "publish_canvas_ungrounded", "research_canvas_unpublished"}
)


def research_canvas_published_for_delivery(state: Mapping[str, Any] | None) -> bool:
    if not isinstance(state, Mapping):
        return False
    if state.get("task_canvas_published"):
        return True
    return canvas_publish_outcome(state) == "published"


def is_research_canvas_unpublished_gap(gap: Any) -> bool:
    return gap_display_line(gap).startswith(_RESEARCH_CANVAS_UNPUBLISHED_GAP_PREFIX)


def is_research_canvas_unpublished_warning(entry: Mapping[str, Any]) -> bool:
    return str(entry.get("code") or "") in _CANVAS_PUBLISH_FAILURE_WARNING_CODES


def reconcile_research_canvas_delivery_gates(
    gaps: Iterable[Any],
    warnings: Iterable[Any],
    *,
    delivery_context: Mapping[str, Any] | None = None,
    canvas_published: bool | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    published = research_canvas_published_for_delivery(delivery_context)
    if canvas_published is True:
        published = True
    gap_lines = list(dict.fromkeys(gap_display_line(value) for value in gaps if gap_display_line(value)))
    warning_items = [dict(value) for value in warnings if isinstance(value, Mapping)]
    if not published:
        return gap_lines, warning_items
    scrubbed_gaps = [gap for gap in gap_lines if not is_research_canvas_unpublished_gap(gap)]
    scrubbed_warnings = [
        entry for entry in warning_items if not is_research_canvas_unpublished_warning(entry)
    ]
    return scrubbed_gaps, scrubbed_warnings


def canvas_gap_blocks_result_acceptance(
    gaps: Iterable[Any],
    warnings: Iterable[Any],
    *,
    delivery_context: Mapping[str, Any] | None = None,
    canvas_published: bool | None = None,
) -> bool:
    reconciled_gaps, reconciled_warnings = reconcile_research_canvas_delivery_gates(
        gaps,
        warnings,
        delivery_context=delivery_context,
        canvas_published=canvas_published,
    )
    if any(is_research_canvas_unpublished_gap(gap) for gap in reconciled_gaps):
        return True
    return any(is_research_canvas_unpublished_warning(entry) for entry in reconciled_warnings)


def augment_task_delivery_gaps(
    result: Mapping[str, Any],
    gaps: list[str],
) -> list[str]:
    """Append explicit delivery gaps from run state (never from prose heuristics)."""

    result_warnings = result.get("task_result_warnings") or result.get("warnings") or []
    merged, _ = reconcile_research_canvas_delivery_gates(
        gaps,
        result_warnings,
        delivery_context=result,
    )
    merged = list(dict.fromkeys(str(value).strip() for value in merged if str(value).strip()))
    canvas_published = research_canvas_published_for_delivery(result)
    canvas_required = bool(result.get("task_canvas_publish_required")) or deep_research_canvas_required(result)
    if canvas_required and not canvas_published:
        merged.append("research_canvas_unpublished: Required research canvas was not published for this run.")
    if not canvas_published:
        for warning in result_warnings:
            if not isinstance(warning, Mapping):
                continue
            code = str(warning.get("code") or "")
            if code in {"research_canvas_publish_failed", "publish_canvas_ungrounded"}:
                merged.append("research_canvas_unpublished: Canvas publish was blocked or failed.")
    for warning in result_warnings:
        if isinstance(warning, Mapping) and str(warning.get("code") or "") == "grounding_requirement_unsatisfied":
            merged.append("document_read_failed: Required document evidence was not established for this result.")
    from runtime_protocol.document_visual_inspection import visual_inspection_delivery_gaps

    merged.extend(visual_inspection_delivery_gaps(result.get("document_visual_inspection")))
    merged, _ = reconcile_research_canvas_delivery_gates(merged, result_warnings, delivery_context=result)
    return list(dict.fromkeys(merged))


def canvas_publish_outcome(state: Mapping[str, Any] | None) -> str:
    if not isinstance(state, Mapping):
        return "not_attempted"
    if state.get("task_canvas_published"):
        return "published"
    if state.get("task_canvas_publish_failed"):
        return "failed"
    for warning in state.get("task_result_warnings") or []:
        if isinstance(warning, Mapping) and warning.get("code") == "research_canvas_publish_failed":
            return "failed"
    return "not_attempted"


def canvas_publish_outcome_note(state: Mapping[str, Any] | None) -> str:
    outcome = canvas_publish_outcome(state)
    if outcome == "published":
        return "Canvas publish outcome: published (research canvas artifact is on this thread)."
    if outcome == "failed":
        failed = state.get("task_canvas_publish_failed") if isinstance(state, Mapping) else None
        message = ""
        if isinstance(failed, Mapping):
            message = str(failed.get("message") or "").strip()
        return (
            "Canvas publish outcome: failed."
            + (f" {message}" if message else " The research canvas was not published.")
        )
    return "Canvas publish outcome: not attempted (no published research canvas for this run)."


def finalize_canvas_answer_prose(
    text: str,
    *,
    canvas_published: bool = False,
) -> str:
    del canvas_published
    return str(text or "").strip()


def manifest_source_id_set(manifest: Any) -> set[str]:
    from runtime_protocol.evidence_manifest import manifest_citation_id_set

    return manifest_citation_id_set(manifest)


def canvas_draft_grounded_in_manifest(draft: Mapping[str, Any], manifest: Any) -> bool:
    from runtime_protocol.canvas_v2_cites import extract_citation_ids
    from runtime_protocol.evidence_manifest import manifest_citation_id_set

    manifest_ids = manifest_citation_id_set(manifest)
    if not manifest_ids:
        return False
    source_text = str(draft.get("source") or "")
    if not source_text.strip():
        return False
    cite_ids = [value.lower() for value in extract_citation_ids(source_text)]
    if not cite_ids:
        return False
    return any(cite_id in manifest_ids for cite_id in cite_ids)


def canvas_absence_limitations_suppressed(state: Mapping[str, Any] | None) -> bool:
    if not isinstance(state, Mapping):
        return False
    if state.get("task_canvas_published") or state.get("task_canvas_publish_required"):
        return True
    draft = state.get("task_canvas_draft")
    return isinstance(draft, Mapping) and bool(draft)