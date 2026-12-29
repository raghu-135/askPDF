"""Control-plane projection of persistence-free runtime results."""

from __future__ import annotations

import logging
from typing import Any, Mapping

from app.db import ChatTurnStatus, ReasoningFormat, create_chat_turn, increment_qa_stats, update_chat_turn_result
from app.services.embedding_model_service import (
    EmbeddingModelResolutionError,
    EmbeddingModelUnavailableError,
    require_thread_embedding_ready,
)

logger = logging.getLogger(__name__)

_DELEGATE_PLACEHOLDER_MARKERS = (
    "waiting for your approval to continue the delegated workflow",
)


async def read_terminal_chat_answer_for_run(run: Any) -> str:
    """Return the best persisted assistant answer for a chat or delegated child run."""

    from app.product_orchestration.repository import AgentWorkflowRepository

    repository = AgentWorkflowRepository()
    candidate_run_ids: list[str] = []
    parent_run_id = str(getattr(run, "parent_run_id", "") or "").strip()
    if parent_run_id:
        candidate_run_ids.append(parent_run_id)
    run_id = str(getattr(run, "id", "") or "").strip()
    if run_id:
        candidate_run_ids.append(run_id)
    for candidate_id in candidate_run_ids:
        turns = await repository.list_chat_turns_for_run(candidate_id)
        turn = next(
            (
                item for item in turns
                if item.agent_run_turn_kind == "assistant_final" and item.agent_run_sequence == 0
            ),
            None,
        )
        if turn is None:
            continue
        payload = turn.payload if isinstance(turn.payload, dict) else {}
        answer = str(payload.get("answer") or "").strip()
        if not answer:
            continue
        lowered = answer.casefold()
        if any(marker in lowered for marker in _DELEGATE_PLACEHOLDER_MARKERS):
            continue
        return answer
    return ""


class AgentRuntimeProjection:
    """Persist canonical product records after runtime execution completes."""

    async def apply_event(self, *, run: Any, event: Any) -> bool:
        """Apply only events newer than the persisted projection sequence."""

        from app.product_orchestration.repository import AgentWorkflowRepository

        event_id = str(getattr(event, "event_id", None) or "")
        sequence = int(getattr(event, "sequence", 0) or 0)
        return await AgentWorkflowRepository().apply_runtime_projection_event(
            run.id,
            event_id=event_id,
            sequence=sequence,
            continuation=getattr(event, "continuation", None),
            checkpoint_boundary_available=getattr(event, "checkpoint_boundary_available", None),
        )

    async def project_terminal_result(self, *, run: Any, result: Mapping[str, Any], terminal_event_id: str | None = None) -> dict[str, Any]:
        from app.services.agent_runtime_reconciliation import record_terminal_result

        await record_terminal_result(run, result, terminal_event_id=terminal_event_id)
        return await self.reconcile_run(run=run, result=result)

    async def persist_trace(self, *, run: Any, events: list[Any]) -> None:
        for event in events:
            await self.apply_event(run=run, event=event)

    async def rebuild_trace_from_events(self, *, run: Any, result: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        """Rebuild the product trace from the canonical runtime journal."""

        from app.product_orchestration.debug_trace import build_debug_payload_from_journal
        from app.product_orchestration.repository import AgentWorkflowRepository

        repository = AgentWorkflowRepository()
        debug = build_debug_payload_from_journal(
            run,
            await repository.list_run_events(run.id),
            result=result,
        )
        if debug is None:
            return None
        await repository.set_run_debug_trace(run.id, debug)
        return debug

    async def project_chat_result(
        self,
        *,
        thread_id: str,
        question: str,
        result: Mapping[str, Any],
        run_context: Mapping[str, Any] | None = None,
        duration_ms: float = 0.0,
        success_context: str = "",
        agent_run_context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        projected = dict(result)
        run_context = run_context or agent_run_context or {}
        status = str(projected.get("status") or "completed")
        agent_error = projected.get("agent_error")
        if status == "failed" and isinstance(agent_error, dict):
            safe = str(agent_error.get("safe_message") or "").strip()
            if safe and not str(projected.get("answer") or projected.get("final_answer") or "").strip():
                projected["answer"] = safe
                projected["final_answer"] = safe
        if status not in {ChatTurnStatus.COMPLETED.value, "failed"}:
            return projected
        from app.services.agent_runtime_reconciliation import result_hash

        run_id = run_context.get("agent_run_id")
        digest = result_hash(projected)
        existing = None
        repository = None
        projection: dict[str, Any] = {}
        delegated_parent_run_id: str | None = None
        if run_id:
            from app.product_orchestration.repository import AgentWorkflowRepository

            repository = AgentWorkflowRepository()
            fresh_run = await repository.get_run(str(run_id))
            if getattr(fresh_run, "task_id", None):
                projected.update(
                    {
                        "answer": projected.get("final_answer") or projected.get("answer") or "",
                        "agent_run_turn_kind": "assistant_final",
                        "agent_run_sequence": 0,
                        "duration_ms": duration_ms,
                    }
                )
                return projected
            projection = dict(
                ((getattr(fresh_run, "run_metadata_json", None) or {}).get("projection") or {})
            )
            applied_hash = projection.get("result_hash")
            if projection.get("status") == "applied":
                if applied_hash != digest:
                    raise ValueError("runtime_terminal_result_conflict")
                projected.update(
                    {
                        "answer": projected.get("final_answer") or projected.get("answer") or "",
                        "chat_turn_id": projection.get("chat_turn_id"),
                        "user_message_id": projection.get("user_message_id"),
                        "assistant_message_id": projection.get("assistant_message_id"),
                        "agent_run_turn_kind": "assistant_final",
                        "agent_run_sequence": 0,
                        "duration_ms": duration_ms,
                    }
                )
                return projected
            if applied_hash and applied_hash != digest:
                raise ValueError("runtime_terminal_result_conflict")

            turns = await repository.list_chat_turns_for_run(str(run_id))
            existing = next(
                (
                    turn for turn in turns
                    if turn.agent_run_turn_kind == "assistant_final" and turn.agent_run_sequence == 0
                ),
                None,
            )
            delegated_parent_run_id = str(getattr(fresh_run, "parent_run_id", "") or "").strip() or None
            if delegated_parent_run_id and existing is None:
                parent_turns = await repository.list_chat_turns_for_run(delegated_parent_run_id)
                existing = next(
                    (
                        turn for turn in parent_turns
                        if turn.agent_run_turn_kind == "assistant_final" and turn.agent_run_sequence == 0
                    ),
                    None,
                )
        if existing is None:
            answer = str(projected.get("final_answer") or projected.get("answer") or "").strip()
            turn_status = ChatTurnStatus.COMPLETED.value if status == ChatTurnStatus.COMPLETED.value else "failed"
            if turn_status == ChatTurnStatus.COMPLETED.value and not answer:
                turn_status = "failed"
                projected["status"] = "failed"
                projected["agent_error"] = {
                    "code": "answer_empty",
                    "safe_message": "The assistant did not produce an answer for this turn.",
                    "message": "The assistant did not produce an answer for this turn.",
                }
                answer = str((projected.get("agent_error") or {}).get("safe_message") or "The assistant did not produce an answer for this turn.")
            elif not answer:
                answer = "I'm sorry, I encountered a technical error while processing your request."
            turn = await create_chat_turn(
                thread_id=thread_id,
                question=question,
                answer=answer,
                rewritten_question=None,
                status=turn_status,
                reasoning=projected.get("reasoning") or "",
                reasoning_available=bool(projected.get("reasoning_available")),
                reasoning_format=projected.get("reasoning_format") or ReasoningFormat.NONE.value,
                web_sources=projected.get("web_sources") or [],
                document_sources=projected.get("document_sources") or [],
                used_chat_ids=projected.get("used_chat_ids") or [],
                clarification_options=None,
                metadata={
                    "agent_workflow_id": run_context.get("agent_workflow_id"),
                    "agent_route": projected.get("route"),
                    "agent_route_reason": projected.get("route_reason"),
                },
                agent_run_id=delegated_parent_run_id or run_id,
                agent_run_turn_kind="assistant_final",
                agent_run_sequence=0,
                agent_trace_refs_json=projected.get("agent_trace_refs"),
            )
        else:
            projected_answer = str(projected.get("final_answer") or projected.get("answer") or "").strip()
            turn_status = ChatTurnStatus.COMPLETED.value if status == ChatTurnStatus.COMPLETED.value else "failed"
            if turn_status == ChatTurnStatus.COMPLETED.value and not projected_answer:
                turn_status = "failed"
                projected["status"] = "failed"
                projected["agent_error"] = {
                    "code": "answer_empty",
                    "safe_message": "The assistant did not produce an answer for this turn.",
                    "message": "The assistant did not produce an answer for this turn.",
                }
                answer = str((projected.get("agent_error") or {}).get("safe_message") or "")
            else:
                answer = projected_answer or str(
                    (getattr(existing, "payload", None) or {}).get("answer") or ""
                )
            if str(getattr(existing, "id", "") or ""):
                updated = await update_chat_turn_result(
                    str(existing.id),
                    answer=answer,
                    status=turn_status,
                    reasoning=projected.get("reasoning") or "",
                    reasoning_available=bool(projected.get("reasoning_available")),
                    reasoning_format=projected.get("reasoning_format") or ReasoningFormat.NONE.value,
                    web_sources=projected.get("web_sources") or [],
                    document_sources=projected.get("document_sources") or [],
                    used_chat_ids=projected.get("used_chat_ids") or [],
                    metadata={
                        "agent_workflow_id": run_context.get("agent_workflow_id"),
                        "agent_route": projected.get("route"),
                        "agent_route_reason": projected.get("route_reason"),
                    },
                    agent_trace_refs_json=projected.get("agent_trace_refs"),
                )
                turn = updated or existing
            else:
                turn = existing
        embedding_model = await _resolve_chat_memory_embedding_model(thread_id, projected)
        llm_name = str(projected.get("llm_model") or run_context.get("llm_model") or "").strip() or None
        if embedding_model:
            from app.services.embedding_materialization_service import index_persisted_chat_turn

            raw_window = projected.get("context_window")
            if raw_window is None:
                raw_window = run_context.get("context_window")
            await index_persisted_chat_turn(
                thread_id=thread_id,
                turn_id=turn.id,
                question=question,
                answer=str(projected.get("final_answer") or projected.get("answer") or ""),
                embedding_model=embedding_model,
                llm_name=llm_name,
                context_window=raw_window if isinstance(raw_window, int) else None,
                message_created_at=turn.completed_at or turn.created_at,
            )
        else:
            logger.warning(
                "Skipping chat-memory indexing for thread %s turn %s because no embedding model is available",
                thread_id,
                turn.id,
            )
        try:
            await increment_qa_stats(thread_id, len(question or "") + len(str(projected.get("answer") or projected.get("final_answer") or "")))
        except Exception:
            pass
        projected.update(
            {
                "answer": projected.get("final_answer") or projected.get("answer") or "",
                "chat_turn_id": turn.id,
                "user_message_id": f"{turn.id}:user",
                "assistant_message_id": f"{turn.id}:assistant",
                "agent_run_turn_kind": "assistant_final",
                "agent_run_sequence": 0,
                "duration_ms": duration_ms,
            }
        )
        if run_id:
            try:
                from app.services.canvas_service import CanvasService

                canvas_service = CanvasService()
                link_run_ids = [str(run_id)]
                if repository is not None:
                    for child in await repository.list_runs_for_thread(thread_id, limit=100):
                        if str(getattr(child, "parent_run_id", "") or "") == str(run_id):
                            link_run_ids.append(str(child.id))
                linked = 0
                for candidate_run_id in dict.fromkeys(link_run_ids):
                    linked += await canvas_service.link_published_canvases_to_turn(
                        thread_id,
                        agent_run_id=candidate_run_id,
                        chat_turn_id=turn.id,
                    )
                if linked == 0 and len(link_run_ids) > 1:
                    logger.debug(
                        "No canvases linked for thread %s parent run %s (tried %s)",
                        thread_id,
                        run_id,
                        link_run_ids,
                    )
            except Exception as exc:
                logger.warning(
                    "link_published_canvases_to_turn failed for thread %s run %s: %s",
                    thread_id,
                    run_id,
                    exc,
                )
        if run_id and repository is not None:
            if hasattr(repository, "update_runtime_projection"):
                await repository.update_runtime_projection(
                    str(run_id),
                    {
                        **projection,
                        "status": "applied",
                        "result_hash": digest,
                        "terminal_event_id": (
                            projected.get("terminal_event_id")
                            or projection.get("terminal_event_id")
                        ),
                        "chat_turn_id": turn.id,
                        "user_message_id": f"{turn.id}:user",
                        "assistant_message_id": f"{turn.id}:assistant",
                    },
                )
        return projected

    async def reconcile_run(self, *, run: Any, result: Mapping[str, Any] | None = None) -> Any:
        """Reapply a known terminal result without recreating paused runs."""

        if result is None:
            return run
        if str(result.get("status") or "") in {"awaiting_human", "paused"}:
            return run
        if getattr(run, "task_id", None):
            await self.rebuild_trace_from_events(run=run, result=result)
            return result
        projected = await self.project_chat_result(
            thread_id=run.thread_id,
            question=str(
                result.get("question")
                or (getattr(run, "run_metadata_json", None) or {}).get("question")
                or ""
            ),
            result=result,
            run_context={"agent_run_id": run.id, "agent_workflow_id": run.workflow_id},
            duration_ms=float(result.get("duration_ms") or 0),
        )
        await self.rebuild_trace_from_events(run=run, result=projected)
        return projected


async def _resolve_chat_memory_embedding_model(thread_id: str, projected: Mapping[str, Any]) -> str | None:
    model = str(projected.get("embedding_model") or "").strip()
    if model:
        return model
    try:
        context = await require_thread_embedding_ready(thread_id)
    except (EmbeddingModelResolutionError, EmbeddingModelUnavailableError) as exc:
        logger.warning("Could not resolve embedding model for chat-memory indexing | thread_id=%s error=%s", thread_id, exc)
        return None
    return str(context.embedding_model or "").strip() or None
