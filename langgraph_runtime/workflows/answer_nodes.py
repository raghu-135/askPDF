from __future__ import annotations

import json
import re
import sys
import time
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from langgraph_runtime.workflows.evidence import (
    combine_evidence,
    corrective_evidence_packets,
    evidence_packets,
    evidence_text_limit,
    final_context_from_state,
    prefetch_refs,
    state_evidence_refs,
)
from langgraph_runtime.workflows.enums import NodeEventStatus, RouterRoute, WorkflowNodeType
from langgraph_runtime.agent.evidence_contract import normalized_canonical_source_id
from langgraph_runtime.workflows.corrective_contracts import CORRECTIVE_BUDGET_REASONS, CORRECTIVE_WORKFLOW_ID
from langgraph_runtime.workflows.parallel_contracts import PARALLEL_REFERENCE_WORKFLOW_ID
from langgraph_runtime.workflows.corrective_nodes import (
    DOCUMENT_SCOPE_DECLINE_ANSWER,
    corrective_document_scope_decline,
    document_scope_decline,
    synthesized_answer_grounded_in_corrective_evidence,
)
from langgraph_runtime.workflows.clarification_terminal import clarification_terminal_state_update
from langgraph_runtime.workflows.workers import _evidence_packet_scores_for_trace
from langgraph_runtime.workflows.document_scope import (
    merged_state_document_sources,
    postprocess_grounded_document_answer,
    suppress_attachment_scope_decline_for_dialogue,
)
from langgraph_runtime.workflows.router_scope import router_attachment_scope_decline
from langgraph_runtime.workflows.prompting import build_final_answer_messages
from langgraph_runtime.agent.canvas_v2_authoring import canvas_emit_enabled
from langgraph_runtime.workflows.canvas_document_visuals import (
    ensure_canvas_document_visuals_in_state,
    visual_prefetch_graph_update,
)
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from langgraph_runtime.workflows.canvas_publish import (
    publish_deep_research_canvas_draft,
    synthesize_with_canvas_publish,
)
from langgraph_runtime.workflows.runtime_invocation import (
    append_event,
    llm_result_metadata,
    log_node_end,
)
from langgraph_runtime.workflows.state import RouterRagState
from langgraph_runtime.workflows.trace import compact_preview, prompt_summary
from langgraph_runtime.models.llm import execution_model_client, get_llm as _default_get_llm


def _get_llm(model_name: str, config: RunnableConfig) -> Any:
    graph_module = sys.modules.get("langgraph_runtime.graph")
    get_llm_fn = getattr(graph_module, "get_llm", _default_get_llm)
    return get_llm_fn(model_name, http_async_client=execution_model_client(config))


async def direct_answer_node(state: RouterRagState, config: RunnableConfig) -> Dict[str, Any]:
    return await answer_from_context_node(state, config, node_name=WorkflowNodeType.DIRECT_ANSWER.value)


async def synthesizer_node(state: RouterRagState, config: RunnableConfig) -> Dict[str, Any]:
    return await answer_from_context_node(state, config, node_name=WorkflowNodeType.SYNTHESIZER.value)


async def answer_from_context_node(state: RouterRagState, config: RunnableConfig, *, node_name: str) -> Dict[str, Any]:
    started = time.perf_counter()
    document_scope_declined = False
    decline = None
    if node_name in {
        WorkflowNodeType.SYNTHESIZER.value,
        WorkflowNodeType.DIRECT_ANSWER.value,
        WorkflowNodeType.ANSWER_REVISER.value,
    }:
        decline = document_scope_decline(state)
        if decline:
            document_scope_declined = True
    if decline is None and state.get("workflow_id") not in {
        PARALLEL_REFERENCE_WORKFLOW_ID,
        CORRECTIVE_WORKFLOW_ID,
    }:
        stale_router_decline = state.get("attachment_scope_decline")
        if stale_router_decline and document_scope_decline(state) is None:
            stale_router_decline = None
        decline = stale_router_decline or router_attachment_scope_decline(
            state, str(state.get("route") or "")
        )
    if (
        decline == DOCUMENT_SCOPE_DECLINE_ANSWER
        and merged_state_document_sources(state)
    ):
        decline = None
    if decline == DOCUMENT_SCOPE_DECLINE_ANSWER and suppress_attachment_scope_decline_for_dialogue(state):
        decline = None
    if decline:
        data = {
            "status": NodeEventStatus.COMPLETED.value,
            "answer_chars": len(decline),
            "output_preview": {"answer": compact_preview(decline)},
        }
        if document_scope_declined:
            data["event_name"] = "document_scope_declined"
        log_node_end(state, node_name, started, data)
        result = {
            "final_answer": decline,
            "reasoning": "",
            "reasoning_available": False,
            "reasoning_format": "none",
            "node_events": append_event(state, node_name, data, started=started, config=config),
        }
        if document_scope_declined:
            result["document_scope_declined"] = True
        return result
    llm = _get_llm(state["llm_model"], config)
    context, context_source = final_context_from_state(state)
    if state.get("evaluator_report"):
        context = combine_evidence(
            context,
            json.dumps(state.get("evaluator_report") or {}, ensure_ascii=True, sort_keys=True),
            label="Evaluator report",
            limit=evidence_text_limit(state),
        )
    if node_name == WorkflowNodeType.ANSWER_REVISER.value and state.get("answer_quality_report"):
        context = combine_evidence(
            context,
            json.dumps(state.get("answer_quality_report") or {}, ensure_ascii=True, sort_keys=True),
            label="Quality-review issues to correct in this single revision",
            limit=evidence_text_limit(state),
        )
    if node_name == WorkflowNodeType.ANSWER_REVISER.value:
        draft_answer = str(state.get("final_answer") or "").strip()
        if draft_answer:
            context = combine_evidence(
                context,
                draft_answer,
                label="Draft answer to revise (update per quality review; do not return empty)",
                limit=evidence_text_limit(state),
            )
    parallel_summary = state.get("parallel_summary") if isinstance(state.get("parallel_summary"), dict) else {}
    dispatch_summary = state.get("dispatch_summary") if isinstance(state.get("dispatch_summary"), dict) else {}
    retrieval_summary = parallel_summary or dispatch_summary
    if retrieval_summary.get("partial_evidence"):
        coverage = {
            key: retrieval_summary.get(key)
            for key in ("planned", "completed", "skipped", "failed", "timed_out")
        }
        context = combine_evidence(
            context,
            json.dumps(coverage, ensure_ascii=True, sort_keys=True),
            label="Retrieval coverage; answer cautiously where evidence is incomplete",
            limit=evidence_text_limit(state),
        )
    if canvas_emit_enabled(state.get("allowed_tool_ids")):
        await ensure_canvas_document_visuals_in_state(state, config, node=node_name)
    messages = build_final_answer_messages(state, context)
    prompt_details = prompt_summary(
        "Final Answer Prompt",
        messages["system"],
        messages["human"],
    )
    failure_data = {
        "input_refs": state_evidence_refs(state) or prefetch_refs(state.get("pre_fetch_bundle") or {}),
        "input_preview": {
            "question": compact_preview(state.get("question")),
            "context_source": context_source,
            "context": compact_preview(context),
            "context_has_table2": "table 2" in str(context or "").casefold(),
        },
        "prompt_summary": prompt_details,
    }
    previous_answer = str(state.get("final_answer") or "").strip()
    published = await synthesize_with_canvas_publish(
        llm,
        [
            SystemMessage(content=messages["system"]),
            HumanMessage(content=messages["human"]),
        ],
        state=state,
        config=config,
        node=node_name,
        started=started,
        failure_data=failure_data,
    )
    if node_name in {
        WorkflowNodeType.SYNTHESIZER.value,
        WorkflowNodeType.ANSWER_REVISER.value,
        WorkflowNodeType.DIRECT_ANSWER.value,
    } and not str(published.get("answer") or "").strip():
        published = await synthesize_with_canvas_publish(
            llm,
            [
                SystemMessage(content=messages["system"]),
                HumanMessage(content=messages["human"]),
            ],
            state=state,
            config=config,
            node=node_name,
            started=started,
            failure_data=failure_data,
            bind_publish_tools=False,
        )
    response = published["response"]
    answer_revision_empty = False
    answer_text_raw = str(published.get("answer") or "").strip()
    if node_name in {
        WorkflowNodeType.SYNTHESIZER.value,
        WorkflowNodeType.ANSWER_REVISER.value,
        WorkflowNodeType.DIRECT_ANSWER.value,
    }:
        if not answer_text_raw:
            if previous_answer:
                published = {**published, "answer": previous_answer}
                answer_revision_empty = node_name == WorkflowNodeType.ANSWER_REVISER.value
            else:
                raise AgentRuntimeError(
                    "answer_empty",
                    "The answer synthesizer returned no user-facing content.",
                    retryable=True,
                    details={"node": node_name},
                )
    data = {
        "status": NodeEventStatus.COMPLETED.value,
        "input_refs": state_evidence_refs(state) or prefetch_refs(state.get("pre_fetch_bundle") or {}),
        "input_preview": {
            "question": compact_preview(state.get("question")),
            "context_source": context_source,
            "context": compact_preview(context),
        },
        "prompt_summary": prompt_details,
        "llm_result_summary": {
            "answer_chars": len(published["answer"] or ""),
            "response_chars": published.get("response_chars"),
            "content_empty": published.get("content_empty"),
            "finish_reason": published.get("finish_reason"),
            "reasoning_available": bool(published["reasoning_available"]),
            "reasoning_format": published["reasoning_format"],
            "llm": llm_result_metadata(
                response,
                model_name=state.get("llm_model"),
                normalized_response=published,
                retry_attempts=published["retry_attempts"],
            ),
        },
        "answer_chars": len(published["answer"] or ""),
        "evidence_chars": len(str(context or "")),
        "output_refs": state_evidence_refs(state) or prefetch_refs(state.get("pre_fetch_bundle") or {}),
        "output_preview": {"answer": compact_preview(published["answer"])},
        "canvas_published": published["published"],
        "evidence_packet_scores": _evidence_packet_scores_for_trace(
            evidence_packets(state),
            {"document_sources": merged_state_document_sources(state)},
        ),
        "synthesizer_context_source": context_source,
        "synthesizer_context_chars": len(str(context or "")),
    }
    log_node_end(state, node_name, started, data)
    from runtime_protocol.research_gaps import finalize_canvas_answer_prose

    answer_text = published["answer"]
    if published.get("published"):
        answer_text = finalize_canvas_answer_prose(answer_text, canvas_published=True)
    if state.get("workflow_id") != CORRECTIVE_WORKFLOW_ID:
        answer_text = postprocess_grounded_document_answer(state, answer_text)
    update: Dict[str, Any] = {
        "final_answer": answer_text,
        "reasoning": published["reasoning"],
        "reasoning_available": published["reasoning_available"],
        "reasoning_format": published["reasoning_format"],
        "node_events": append_event(state, node_name, data, started=started, config=config),
    }
    if answer_revision_empty:
        update["answer_revision_empty"] = True
    if published.get("published"):
        update["task_canvas_published"] = True
    elif int(published.get("publish_tool_calls") or 0) > 0:
        update["task_canvas_publish_failed"] = {
            "code": "publish_canvas_failed",
            "message": "The research canvas could not be published for this answer.",
        }
    if canvas_emit_enabled(state.get("allowed_tool_ids")):
        update.update(visual_prefetch_graph_update(state))
    return update


async def finalizer_node(state: RouterRagState, config: RunnableConfig) -> Dict[str, Any]:
    started = time.perf_counter()
    if state.get("workflow_id") == CORRECTIVE_WORKFLOW_ID and (
        state.get("grounded_answer_route") == "finalize_cautious"
        or state.get("corrective_retrieval_route") == "insufficient"
    ):
        scope = corrective_document_scope_decline(state)
        if scope:
            data = {
                "status": NodeEventStatus.COMPLETED.value,
                "event_name": "document_scope_declined",
                "answer_chars": len(scope),
                "output_preview": {"answer": compact_preview(scope)},
            }
            log_node_end(state, WorkflowNodeType.FINALIZER.value, started, data)
            return {
                "final_answer": scope,
                "reasoning": "",
                "reasoning_available": False,
                "reasoning_format": "none",
                "node_events": append_event(state, WorkflowNodeType.FINALIZER.value, data, started=started, config=config),
            }
        valid_source_ids = {
            normalized
            for packet in corrective_evidence_packets(state)
            for source_id in packet.get("source_ids") or []
            if (normalized := normalized_canonical_source_id(source_id))
        }
        contradictions = []
        invalid_citation_count = 0
        for raw in state.get("contradiction_report") or []:
            if not isinstance(raw, dict):
                continue
            source_ids = []
            for value in raw.get("source_ids") or []:
                normalized = normalized_canonical_source_id(value)
                if normalized and normalized in valid_source_ids:
                    source_ids.append(normalized)
                else:
                    invalid_citation_count += 1
            contradictions.append({**raw, "source_ids": sorted(set(source_ids))})
        contradicted_claim_ids = {
            str(claim_id) for item in contradictions for claim_id in item.get("claim_ids") or [] if claim_id
        }
        verified = []
        for raw in state.get("verified_claims") or []:
            if not isinstance(raw, dict) or not raw.get("claim") or raw.get("claim_id") in contradicted_claim_ids:
                continue
            source_ids = []
            for value in raw.get("source_ids") or []:
                normalized = normalized_canonical_source_id(value)
                if normalized and normalized in valid_source_ids:
                    source_ids.append(normalized)
                else:
                    invalid_citation_count += 1
            if source_ids:
                verified.append({**raw, "source_ids": sorted(set(source_ids))})
        if contradictions and any(not item.get("claim_ids") for item in contradictions):
            verified = []
        gaps = [str(item) for item in state.get("unresolved_gaps") or state.get("evidence_gaps") or [] if str(item).strip()]
        prose_answer = str(state.get("final_answer") or "").strip()
        prose_grounded = synthesized_answer_grounded_in_corrective_evidence(state, prose_answer)
        if verified:
            if len(verified) == 1 and not contradictions:
                claim = str(verified[0].get("claim") or "").strip()
                quoted = re.findall(r"['\"]([^'\"]{4,})['\"]", claim)
                if quoted:
                    answer = quoted[-1].strip()
                elif len(claim) <= 160:
                    answer = claim
                else:
                    answer = "Verified findings:\n" + f"- {claim} ({', '.join(verified[0].get('source_ids') or [])})"
                gaps = []
            else:
                lines = [
                    f"- {item['claim']} ({', '.join(item.get('source_ids') or [])})"
                    for item in verified
                ]
                answer = "Verified findings:\n" + "\n".join(lines)
        elif prose_grounded:
            answer = prose_answer
            gaps = []
        else:
            answer = (
                corrective_document_scope_decline(state)
                or "I could not verify a substantive answer from the available evidence."
            )
        if contradictions:
            answer += "\n\nUnresolved source disagreements:\n" + "\n".join(
                f"- {item.get('claim') or item.get('reason') or 'Conflicting evidence'}"
                + (f" ({', '.join(item.get('source_ids') or [])})" if item.get("source_ids") else "")
                for item in contradictions
            )
        if gaps:
            answer += "\n\nUnresolved evidence gaps:\n" + "\n".join(f"- {gap}" for gap in gaps)
        answer = postprocess_grounded_document_answer(state, answer)
        reason = str(state.get("corrective_budget_exhausted_reason") or "")
        if (
            reason in CORRECTIVE_BUDGET_REASONS
            and answer != DOCUMENT_SCOPE_DECLINE_ANSWER
        ):
            answer += f"\n\nCorrection stopped because the {reason.replace('_', ' ')} budget was exhausted."
        data = {
            "status": NodeEventStatus.COMPLETED.value,
            "event_name": "corrective.finalized_cautiously",
            "answer_chars": len(answer),
            "verified_claim_count": len(verified),
            "unresolved_gap_count": len(gaps),
            "contradiction_count": len(contradictions),
            "budget_exhausted_reason": reason,
            "termination_reason": state.get("corrective_termination_reason") or None,
            "invalid_final_citation_count": invalid_citation_count,
            "output_refs": state_evidence_refs(state),
            "output_preview": {"answer": compact_preview(answer)},
        }
        log_node_end(state, WorkflowNodeType.FINALIZER.value, started, data)
        return {
            "final_answer": answer,
            "reasoning": "",
            "reasoning_available": False,
            "reasoning_format": "none",
            "node_events": append_event(state, WorkflowNodeType.FINALIZER.value, data, started=started, config=config),
        }
    if state.get("clarification_options") and not state.get("final_answer"):
        options = list(state["clarification_options"])
        data = {
            "status": NodeEventStatus.COMPLETED.value,
            "answer_chars": 0,
            "output_preview": {
                "clarification_options": options,
            },
            "llm_result_summary": {
                "clarification_option_count": len(options),
            },
        }
        log_node_end(state, WorkflowNodeType.FINALIZER.value, started, data)
        return {
            **clarification_terminal_state_update(options),
            "reasoning": "",
            "reasoning_available": False,
            "reasoning_format": "none",
            "node_events": append_event(state, WorkflowNodeType.FINALIZER.value, data, started=started, config=config),
        }
    canvas_update: Dict[str, Any] = {}
    draft = state.get("task_canvas_draft")
    if (
        state.get("agent_task_id")
        and not state.get("task_canvas_published")
        and isinstance(draft, dict)
        and draft
        and str(state.get("final_answer") or "").strip()
    ):
        from runtime_protocol.research_gaps import canvas_draft_grounded_in_manifest

        from runtime_protocol.evidence_manifest import manifest_entries_for_grounding

        manifest = manifest_entries_for_grounding(state.get("task_evidence_manifest") or [])
        if state.get("task_canvas_publish_required") and not canvas_draft_grounded_in_manifest(draft, manifest):
            published = {
                "ok": False,
                "error": {
                    "code": "publish_canvas_ungrounded",
                    "message": (
                        "The canvas draft does not cite retrieved document evidence from this run. "
                        "Publish was blocked to avoid a fabricated summary."
                    ),
                },
            }
        else:
            published = await publish_deep_research_canvas_draft(
                draft,
                state=state,
                config=config,
                node=WorkflowNodeType.FINALIZER.value,
            )
        if published and published.get("id"):
            canvas_update = {
                "task_canvas_published": True,
                "task_canvas_ref": {"id": published["id"], "title": published.get("title") or "Research canvas"},
            }
        elif published and published.get("ok") is False:
            error = published.get("error") if isinstance(published.get("error"), dict) else {}
            code = str(error.get("code") or "publish_canvas_failed")
            message = str(
                error.get("message")
                or "The research canvas could not be published; the summary was not delivered on canvas."
            )
            canvas_update = {
                "task_canvas_publish_failed": {"code": code, "message": message},
                "task_result_warnings": [
                    *[
                        dict(value)
                        for value in state.get("task_result_warnings") or []
                        if isinstance(value, dict)
                    ],
                    {
                        "code": "research_canvas_publish_failed",
                        "message": message,
                        "details": {"tool_error_code": code},
                    },
                ],
                "task_incomplete_reasons": list(dict.fromkeys([
                    *[str(value) for value in state.get("task_incomplete_reasons") or [] if str(value).strip()],
                    "research_canvas_unpublished",
                ])),
            }
    terminal_answer = str(state.get("final_answer") or "").strip()
    if not terminal_answer and not state.get("clarification_options"):
        data = {
            "status": NodeEventStatus.FAILED.value,
            "answer_chars": 0,
            "output_preview": {"answer": ""},
            "error": {"code": "answer_empty", "message": "The workflow completed without a user-facing answer."},
        }
        log_node_end(state, WorkflowNodeType.FINALIZER.value, started, data)
        return {
            "agent_error": {
                "code": "answer_empty",
                "message": "The workflow completed without a user-facing answer.",
                "retryable": True,
            },
            "node_events": append_event(state, WorkflowNodeType.FINALIZER.value, data, started=started, config=config),
        }
    data = {
        "status": NodeEventStatus.COMPLETED.value,
        "answer_chars": len(state.get("final_answer") or ""),
        "output_refs": state_evidence_refs(state),
        "output_preview": {"answer": compact_preview(state.get("final_answer"))},
    }
    if canvas_update.get("task_canvas_publish_failed"):
        data["canvas_publish_failed"] = dict(canvas_update["task_canvas_publish_failed"])
    if canvas_update.get("task_canvas_ref"):
        data["canvas_ref"] = canvas_update["task_canvas_ref"]
    final_answer = str(state.get("final_answer") or "")
    if state.get("workflow_id") != CORRECTIVE_WORKFLOW_ID:
        final_answer = postprocess_grounded_document_answer(state, final_answer)
    if canvas_update.get("task_canvas_published"):
        from runtime_protocol.research_gaps import finalize_canvas_answer_prose

        final_answer = finalize_canvas_answer_prose(final_answer, canvas_published=True)
        data["answer_chars"] = len(final_answer)
        data["output_preview"] = {"answer": compact_preview(final_answer)}
    log_node_end(state, WorkflowNodeType.FINALIZER.value, started, data)
    return {
        **canvas_update,
        **({"final_answer": final_answer} if canvas_update.get("task_canvas_published") else {}),
        "node_events": append_event(state, WorkflowNodeType.FINALIZER.value, data, started=started, config=config),
    }
