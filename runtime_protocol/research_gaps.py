"""Shared deep-research gap filtering for control plane and runtime workers."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

_OBJECTIVE_WEB_EVIDENCE_PATTERN = re.compile(
    r"\b(web\s+search|live\s+web|industry\s+(?:benchmark|comparison)|external\s+sources?|web\s+benchmarks?)\b",
    re.IGNORECASE,
)
_WAIVE_WEB_GUIDANCE_PATTERN = re.compile(
    r"\b(skip|omit|ignore|waive|without|no\s+need\s+for)\b[\s\S]{0,40}\b(web|benchmarks?|industry\s+comparison)",
    re.IGNORECASE,
)

_INDEX_READINESS_GAP_MARKERS = (
    "document index is not ready",
    "document conversion is not ready",
    "document context is being repaired",
)


def text_cites_document_evidence(*texts: str) -> bool:
    joined = "\n".join(str(text or "") for text in texts)
    if re.search(r"`doc:", joined):
        return True
    if re.search(r"\[Source:\s*PDF:", joined, re.IGNORECASE):
        return True
    if re.search(r"\([^)]+\.pdf,\s*page\s+\d+\)", joined, re.IGNORECASE):
        return True
    if re.search(r"\.pdf\b", joined, re.IGNORECASE) and re.search(r"\bpage\s+\d+\b", joined, re.IGNORECASE):
        return True
    return False


def gap_mentions_index_not_ready(gap: str) -> bool:
    lowered = str(gap or "").casefold().strip()
    if not lowered:
        return False
    if any(marker in lowered for marker in _INDEX_READINESS_GAP_MARKERS):
        return True
    if lowered in {"document index not ready", "index not ready"}:
        return True
    return bool(re.search(r"document\s+index\s+(?:is\s+)?not\s+(\w+\s+)*ready", lowered))


def limitation_topic_keys(text: str) -> set[str]:
    lowered = str(text or "").casefold()
    topics: set[str] = set()
    if gap_mentions_index_not_ready(lowered) or re.search(
        r"\bindex(?:ing)?\s+(?:is\s+)?not\s+ready\b", lowered
    ):
        topics.add("index_readiness")
    if re.search(
        r"\bno\s+staff\b|staff\s+information\s+not|without\s+staff|does\s+not\s+provide\s+(?:any\s+)?staff",
        lowered,
    ):
        topics.add("staff_absence")
    if "web search is off" in lowered or "web benchmarks" in lowered:
        topics.add("web_off")
    return topics


_DOCUMENT_EVIDENCE_TOOLS = frozenset({"search_knowledge", "read_context"})


def manifest_has_document_evidence(manifest: Any) -> bool:
    if not isinstance(manifest, list):
        return False
    from runtime_protocol.hermes_mcp_tool_name import canonical_askpdf_tool_name

    for entry in manifest:
        if not isinstance(entry, Mapping):
            continue
        for key in ("source_id", "id", "canonical_source_id"):
            raw = str(entry.get(key) or "").strip()
            if raw.startswith("doc:") or raw.startswith("src_"):
                return True
        if entry.get("file_hash") or entry.get("document_id"):
            return True
        tool_name = canonical_askpdf_tool_name(str(entry.get("tool_name") or ""))
        if tool_name in _DOCUMENT_EVIDENCE_TOOLS:
            if int(entry.get("result_count") or 0) > 0:
                return True
            if str(entry.get("evidence_type") or "").strip().lower() == "document":
                return True
    return False


def filter_stale_index_readiness_gaps(
    gaps: list[str],
    *,
    manifest: Any = None,
    evidence_texts: Iterable[str] = (),
) -> list[str]:
    """Drop transient indexing gaps when manifest or synthesis already cites document evidence."""
    if not gaps:
        return gaps
    has_doc_evidence = manifest_has_document_evidence(manifest) or text_cites_document_evidence(*evidence_texts)
    if not has_doc_evidence:
        return gaps
    kept: list[str] = []
    for gap in gaps:
        if gap_mentions_index_not_ready(gap):
            continue
        kept.append(gap)
    return kept


def normalize_limitation_key(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]+", "", str(text or "").casefold())).strip()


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


def guidance_waives_web_benchmarks(*texts: str) -> bool:
    return any(_WAIVE_WEB_GUIDANCE_PATTERN.search(str(text or "")) for text in texts)


def objective_requests_live_web(objective: str) -> bool:
    return bool(_OBJECTIVE_WEB_EVIDENCE_PATTERN.search(str(objective or "")))


def web_evidence_plan_gaps(
    objective: str,
    web_search_mode: str,
    *guidance_texts: str,
) -> list[str]:
    if guidance_waives_web_benchmarks(*guidance_texts):
        return []
    if not objective_requests_live_web(objective):
        return []
    if web_search_mode == "off":
        return [
            "Web benchmarks or live web evidence were requested in the objective, but web search is off for this task.",
        ]
    return []


_NEGATIVE_LIMITATION_PATTERN = re.compile(
    r"\b(?:no|not|missing|without|lack(?:s|ing)?|absent|never|did\s+not|does\s+not|didn't|doesn't)\b",
    re.IGNORECASE,
)


def _limitation_denies_canvas_presence(text: str) -> bool:
    lowered = str(text or "").casefold()
    if "canvas" not in lowered:
        return False
    return bool(_NEGATIVE_LIMITATION_PATTERN.search(lowered))


def _limitation_denies_document_citations(text: str) -> bool:
    lowered = str(text or "").casefold()
    if "citation" not in lowered:
        return False
    return bool(_NEGATIVE_LIMITATION_PATTERN.search(lowered))


def _limitation_denies_publish_canvas_tool(text: str) -> bool:
    lowered = str(text or "").casefold()
    if "canvas" not in lowered or "publish" not in lowered:
        return False
    return bool(
        _NEGATIVE_LIMITATION_PATTERN.search(lowered)
        or re.search(r"\b(?:follow|instruction|tool)\b", lowered)
    )


def _limitation_denies_draft_answer_for_evaluator(text: str) -> bool:
    lowered = str(text or "").casefold()
    if re.search(r"\bno\s+claims?\s+or\s+data\b", lowered) and _NEGATIVE_LIMITATION_PATTERN.search(lowered):
        return True
    if "draft" not in lowered and "evaluation" not in lowered:
        return False
    if re.search(r"draft\s+answer", lowered) and _NEGATIVE_LIMITATION_PATTERN.search(lowered):
        return True
    return bool(
        re.search(r"\bno\b.+\b(?:present|included|provided)\b.+\bevaluation\b", lowered)
        or (
            re.search(r"\bno\s+claims?\b", lowered)
            and _NEGATIVE_LIMITATION_PATTERN.search(lowered)
        )
        or (
            re.search(r"\bno\s+claims?\s+or\s+data\b", lowered)
            and _NEGATIVE_LIMITATION_PATTERN.search(lowered)
        )
    )


def _limitation_denies_canvas_output_absence(text: str) -> bool:
    lowered = str(text or "").casefold()
    if "output" not in lowered and "tool" not in lowered:
        return False
    return bool(
        re.search(r"\bno\s+such\s+output\b", lowered)
        or (
            "publish" in lowered
            and "canvas" in lowered
            and _NEGATIVE_LIMITATION_PATTERN.search(lowered)
        )
    )


def is_false_canvas_absence_limitation(text: str) -> bool:
    return (
        _limitation_denies_canvas_presence(text)
        or _limitation_denies_document_citations(text)
        or _limitation_denies_publish_canvas_tool(text)
        or _limitation_denies_draft_answer_for_evaluator(text)
        or _limitation_denies_canvas_output_absence(text)
    )


def canvas_absence_limitations_suppressed(state: Mapping[str, Any] | None) -> bool:
    if not isinstance(state, Mapping):
        return False
    if state.get("task_canvas_published") or state.get("task_canvas_publish_required"):
        return True
    draft = state.get("task_canvas_draft")
    return isinstance(draft, Mapping) and bool(draft)


def filter_false_canvas_absence_limitations(issues: list[str]) -> list[str]:
    return [issue for issue in issues if not is_false_canvas_absence_limitation(issue)]


def strip_false_canvas_limitations_block(text: str) -> str:
    raw = str(text or "")
    match = re.search(r"(?:^|\n\n)Limitations:\s*(.+)$", raw, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return raw.strip()
    prefix = raw[:match.start()].rstrip()
    issues = [part.strip() for part in match.group(1).split(";") if part.strip()]
    kept = filter_false_canvas_absence_limitations(issues)
    if not kept:
        return prefix
    return f"{prefix}\n\nLimitations: {'; '.join(kept)}".strip()


_CANVAS_PUBLISH_CHAT_FALLBACK = "Published a research canvas with cited claims from your documents."


def objective_requests_canvas_artifact(objective: str) -> bool:
    text = str(objective or "").lower()
    markers = (
        "canvas",
        "comparison",
        "compare papers",
        "timeline",
        "evidence map",
        "evidence matrix",
    )
    return any(marker in text for marker in markers)


def _subagent_document_read_failures(result: Mapping[str, Any]) -> bool:
    for packet in result.get("task_result_packets") or []:
        if not isinstance(packet, Mapping):
            continue
        error = packet.get("error") if isinstance(packet.get("error"), Mapping) else {}
        code = str(error.get("code") or "")
        if code in {"subagent_timeout", "subagent_failed"}:
            summary = str(packet.get("summary") or "").casefold()
            title_hint = str(packet.get("todo_id") or "").casefold()
            if "retrieve" in summary or "page" in summary or "pdf" in summary or "retrieve" in title_hint:
                return True
        status = str(packet.get("status") or "")
        if status == "timed_out":
            return True
    return False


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
    text = gap_display_line(gap)
    return text.startswith(_RESEARCH_CANVAS_UNPUBLISHED_GAP_PREFIX)


def is_research_canvas_unpublished_warning(entry: Mapping[str, Any]) -> bool:
    return str(entry.get("code") or "") in _CANVAS_PUBLISH_FAILURE_WARNING_CODES


def reconcile_research_canvas_delivery_gates(
    gaps: Iterable[Any],
    warnings: Iterable[Any],
    *,
    delivery_context: Mapping[str, Any] | None = None,
    canvas_published: bool | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Drop stale canvas-unpublished gaps/warnings when a research canvas is published."""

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
    """Add explicit delivery gaps when canvas or document evidence did not land."""
    result_warnings = result.get("task_result_warnings") or result.get("warnings") or []
    merged, _ = reconcile_research_canvas_delivery_gates(
        gaps,
        result_warnings,
        delivery_context=result,
    )
    merged = list(dict.fromkeys(str(value).strip() for value in merged if str(value).strip()))
    canvas_published = research_canvas_published_for_delivery(result)
    objective = str(result.get("objective") or result.get("question") or "")
    canvas_required = (
        bool(result.get("task_canvas_publish_required"))
        or objective_requests_canvas_artifact(objective)
        or deep_research_canvas_required(result)
    )
    if canvas_required and not canvas_published:
        merged.append("research_canvas_unpublished: Required research canvas was not published for this run.")
    manifest = result.get("task_evidence_manifest")
    has_doc_manifest = manifest_has_document_evidence(manifest)
    final_text = str(result.get("final_answer") or result.get("answer") or "")
    if canvas_required and not has_doc_manifest and not text_cites_document_evidence(final_text):
        merged.append("document_read_failed: Page text from the attached PDF was not retrieved before synthesis.")
    if not has_doc_manifest and _subagent_document_read_failures(result):
        merged.append("document_read_failed: A document retrieval worker timed out or failed before evidence was available.")
    if not canvas_published:
        for warning in result_warnings:
            if not isinstance(warning, Mapping):
                continue
            code = str(warning.get("code") or "")
            if code in {"research_canvas_publish_failed", "publish_canvas_ungrounded"}:
                merged.append("research_canvas_unpublished: Canvas publish was blocked or failed.")
    for warning in result_warnings:
        if not isinstance(warning, Mapping):
            continue
        if str(warning.get("code") or "") == "grounding_requirement_unsatisfied":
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
    original = str(text or "").strip()
    cleaned = strip_false_canvas_limitations_block(original)
    if cleaned.strip():
        return cleaned
    if canvas_published:
        return _CANVAS_PUBLISH_CHAT_FALLBACK
    return original


def _manifest_source_aliases(entry: Mapping[str, Any]) -> set[str]:
    aliases: set[str] = set()
    for key in ("source_id", "id", "canonical_source_id"):
        raw = str(entry.get(key) or "").strip()
        if raw:
            aliases.add(raw)
    file_hash = str(entry.get("file_hash") or entry.get("document_id") or "").strip()
    chunk_id = str(entry.get("chunk_id") or entry.get("source_id") or "").strip()
    if file_hash and chunk_id.startswith("src_"):
        aliases.add(chunk_id)
        aliases.add(f"doc:{file_hash}:c-{chunk_id.removeprefix('src_')}")
    return aliases


def manifest_source_id_set(manifest: Any) -> set[str]:
    ids: set[str] = set()
    if not isinstance(manifest, list):
        return ids
    for entry in manifest:
        if isinstance(entry, Mapping):
            ids |= _manifest_source_aliases(entry)
    return ids


def _manifest_matches_cite_id(cite_id: str, manifest_ids: set[str]) -> bool:
    normalized = str(cite_id or "").strip().lower()
    if not normalized:
        return False
    if normalized in manifest_ids:
        return True
    if normalized.startswith("doc:"):
        for manifest_id in manifest_ids:
            if not manifest_id.startswith("doc:"):
                continue
            if normalized == manifest_id:
                return True
            if normalized.split(":", 2)[1:2] == manifest_id.split(":", 2)[1:2]:
                if normalized.endswith(manifest_id.split(":", 2)[-1]):
                    return True
    if normalized.startswith("src_"):
        for manifest_id in manifest_ids:
            if manifest_id == normalized:
                return True
            if manifest_id.startswith("doc:") and manifest_id.endswith(normalized.removeprefix("src_")):
                return True
    return False


def canvas_draft_grounded_in_manifest(draft: Mapping[str, Any], manifest: Any) -> bool:
    """True when the v2 canvas source cites at least one manifest-backed id."""

    from runtime_protocol.canvas_v2_cites import extract_citation_ids
    from runtime_protocol.evidence_manifest import manifest_entries_for_grounding

    grounded_manifest = manifest_entries_for_grounding(manifest)
    manifest_ids = {value.lower() for value in manifest_source_id_set(grounded_manifest)}
    if not manifest_ids:
        return False
    source_text = str(draft.get("source") or "")
    if not source_text.strip():
        return False
    cite_ids = [value.lower() for value in extract_citation_ids(source_text)]
    if not cite_ids:
        return False
    return any(_manifest_matches_cite_id(cite_id, manifest_ids) for cite_id in cite_ids)


def dedupe_critic_issues(issues: list[str], gaps: list[str]) -> list[str]:
    gap_keys = {normalize_limitation_key(value) for value in gaps if str(value).strip()}
    gap_keys = {value for value in gap_keys if value}
    gap_topics: set[str] = set()
    for gap in gaps:
        gap_topics |= limitation_topic_keys(gap)
    deduped: list[str] = []
    for issue in issues:
        issue_key = normalize_limitation_key(issue)
        if not issue_key:
            continue
        issue_topics = limitation_topic_keys(issue)
        if issue_topics and issue_topics <= gap_topics:
            continue
        redundant = False
        for gap_key in gap_keys:
            if issue_key == gap_key:
                redundant = True
                break
            if len(issue_key) >= 8 and issue_key in gap_key:
                redundant = True
                break
            if len(gap_key) >= 8 and gap_key in issue_key:
                redundant = True
                break
        if not redundant:
            deduped.append(issue)
    return deduped
