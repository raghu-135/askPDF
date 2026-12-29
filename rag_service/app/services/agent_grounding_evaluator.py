"""Product-owned grounding evaluation for agent task results."""

from __future__ import annotations

from typing import Any, Mapping

from runtime_protocol.hermes_mcp_tool_name import canonical_askpdf_tool_name
from runtime_protocol.evidence_manifest import manifest_has_document_evidence


DOCUMENT_EVIDENCE_TOOLS = frozenset({"search_knowledge", "read_context"})
RESEARCH_EVIDENCE_TOOLS = frozenset({
    "search_durable_memory",
    "search_web",
    "wikipedia",
    "wikidata",
    "arxiv",
    "pubmed",
    "semantic_scholar",
    "stack_exchange",
    "yahoo_finance_news",
})
MANIFEST_EVIDENCE_TOOLS = DOCUMENT_EVIDENCE_TOOLS | RESEARCH_EVIDENCE_TOOLS


def _event_payload(event: Any) -> Mapping[str, Any]:
    payload = getattr(event, "payload_json", None) or getattr(event, "payload", None) or {}
    return payload if isinstance(payload, Mapping) else {}


def _error_code(value: Any) -> str:
    """Read error codes defensively across runtime event envelopes.

    Some upstream runtimes use ``error: true`` as a failure marker and put
    the detailed error elsewhere (or omit it). A boolean must never be
    treated as a mapping during product-owned grounding evaluation.
    """

    if isinstance(value, Mapping):
        return str(value.get("code") or "tool_failed")
    return "tool_failed"


class AgentGroundingEvaluator:
    """Evaluate askPDF's evidence policy from neutral runtime records."""

    def evaluate(
        self,
        result: Mapping[str, Any],
        events: list[Any],
        *,
        documents_present: bool,
        artifacts: list[Any] | None = None,
    ) -> dict[str, Any]:
        successful_tools: list[Mapping[str, Any]] = []
        failures: list[Mapping[str, Any]] = []
        for event in events:
            payload = _event_payload(event)
            kind = str(getattr(event, "kind", ""))
            if kind == "tool.completed" and payload.get("ok") is True and int(payload.get("result_count") or 0) > 0:
                successful_tools.append(payload)
            elif kind == "tool.failed":
                failures.append(payload)

        eligible = DOCUMENT_EVIDENCE_TOOLS if documents_present else DOCUMENT_EVIDENCE_TOOLS | RESEARCH_EVIDENCE_TOOLS
        qualifying = [
            item
            for item in successful_tools
            if canonical_askpdf_tool_name(str(item.get("tool_name") or "")) in eligible
        ]
        read_context_ok = any(
            canonical_askpdf_tool_name(str(item.get("tool_name") or "")) == "read_context"
            and int(item.get("result_count") or 0) > 0
            for item in successful_tools
        )
        evidence = result.get("task_evidence_manifest") if isinstance(result, Mapping) else None
        report = result.get("grounding_report") if isinstance(result, Mapping) else None
        verified_claims = report.get("verified_claims") if isinstance(report, Mapping) else None
        fallback_count = (
            len(verified_claims)
            if isinstance(verified_claims, list)
            else self._evidence_artifact_count(evidence, artifacts)
            if isinstance(evidence, list)
            else 0
        )
        result_count = sum(int(item.get("result_count") or 0) for item in qualifying)
        manifest_doc_evidence = manifest_has_document_evidence(evidence) if isinstance(evidence, list) else False
        grounded = bool(qualifying) or (not successful_tools and fallback_count > 0)
        if documents_present and qualifying:
            grounded = grounded and (read_context_ok or manifest_doc_evidence)
        return {
            "requirement": "document" if documents_present else "research",
            "grounded": grounded,
            "evidence_result_count": result_count or fallback_count,
            "successful_evidence_tools": sorted({str(item.get("tool_name")) for item in qualifying}),
            "failed_tool_count": len(failures),
            "failure_codes": sorted({_error_code(item.get("error")) for item in failures}),
        }

    @staticmethod
    def _evidence_artifact_count(evidence: list[Any], artifacts: list[Any] | None) -> int:
        if artifacts is None:
            return len(evidence)
        artifact_ids = {
            str(getattr(artifact, "id", "") or "")
            for artifact in artifacts
            if str(getattr(artifact, "validity", "valid") or "valid") == "valid"
            and getattr(artifact, "deleted_at", None) is None
        }
        return sum(1 for item in evidence if isinstance(item, Mapping) and str(item.get("id") or "") in artifact_ids)
