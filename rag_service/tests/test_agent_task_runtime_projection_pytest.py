from __future__ import annotations

import uuid
from dataclasses import replace
from types import SimpleNamespace

from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from app.db.jsonb_utils import replace_jsonb_field
from app.db.models_sqlmodel import (
    AgentRun,
    AgentRuntimeOperation,
    AgentTask,
    AgentTaskArtifact,
    AgentTaskEvent,
    AgentTaskRuntimeDelta,
    AgentTaskCommand,
    AgentWorkflow,
)
from app.services import agent_task_repository as repository
from app.services.agent_task_budgets import initial_budget_state
from app.services.agent_task_runtime_projection import (
    RuntimeTaskProjectionConflict,
    _enrich_result_gaps,
    _merge_budget,
    _result_review_body,
    _result_review_title,
    _result_review_trigger,
    apply_neutral_task_completion,
    apply_runtime_task_delta,
)
from app.services.agent_task_runtime import _task_runtime_operation_id, _task_result_with_usage
from runtime_protocol.contracts import RuntimeCourseCorrectionOutcome, RuntimePlanChange, TaskOrchestrationDelta
from runtime_protocol.deep_research_todo import NON_TERMINAL_TODO_STATUSES
from runtime_protocol.events import create_runtime_event


def test_human_pause_usage_does_not_fabricate_a_terminal_task_result():
    usage = {"tool_calls": 1, "active_runtime_ms": 100, "measured_dimensions": ["tool_calls", "active_runtime_ms"]}
    assert _task_result_with_usage({}, usage) == {}
    task_result = {"status": "completed", "usage": {"model_tokens": 25, "measured_dimensions": ["model_tokens"]}}
    merged = _task_result_with_usage(task_result, usage)
    assert merged["status"] == "completed"
    assert merged["usage"]["tool_calls"] == 1
    assert merged["usage"]["model_tokens"] == 25
    assert merged["usage"]["measured_dimensions"] == ["model_tokens", "tool_calls", "active_runtime_ms"]
    assert "tool_calls" not in task_result["usage"]


def test_task_runtime_operation_id_changes_for_each_resumed_interrupt():
    task = SimpleNamespace(id="task-1")
    run = SimpleNamespace(
        id="run-1",
        task_attempt=1,
        _fresh_runtime_run=False,
        pending_interrupt_json={
            "status": "resumed",
            "resume_version": 1,
            "interrupt_id": "interrupt-1",
        },
    )

    first = _task_runtime_operation_id(task, run)
    run.pending_interrupt_json = {
        "status": "resumed",
        "resume_version": 1,
        "interrupt_id": "interrupt-2",
    }

    assert first != _task_runtime_operation_id(task, run)


async def _task_and_run(test_session_maker, sample_thread):
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentWorkflow(
                id="runtime-projection-workflow",
                name=f"Runtime projection {uuid.uuid4()}",
                description="projection test",
                visibility="builtin",
                is_builtin=True,
                framework="langgraph",
                builder_id="langgraph_graph",
                spec_json={"schema_version": 1, "workflow_id": "runtime-projection-workflow"},
            ))
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=None,
        workflow_id="runtime-projection-workflow",
        objective="Research safely",
        idempotency_key=str(uuid.uuid4()),
        config={
            "enabled_profiles": ["document_researcher"],
            "limits": {"max_model_calls": 10, "wake_limit_seconds": 600},
        },
    )
    run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json={"schema_version": 1},
        run_metadata_json={"run_kind": "agent_task"},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run)
    run = await repository.attach_run(task.id, run)
    task = await repository.get_task(task.id)
    assert task is not None
    return task, run


@pytest.mark.asyncio
async def test_projection_recovery_task_is_reserved_for_reconciler(
    test_session_maker, sample_thread,
):
    task, _ = await _task_and_run(test_session_maker, sample_thread)
    await repository.set_task_runtime_status(
        task.id,
        "running",
        phase="runtime_projection_recovery_required",
        reason="runtime_task_projection_conflict",
    )

    assert await repository.claim_next_task("ordinary-task-worker") is None


@pytest.mark.asyncio
async def test_claim_next_task_claims_queued_task_after_start_command(
    test_session_maker, sample_thread,
):
    task, _ = await _task_and_run(test_session_maker, sample_thread)
    queued_task, _, _ = await repository.apply_command(
        task.id,
        action="start",
        idempotency_key=str(uuid.uuid4()),
        expected_version=task.version,
    )
    assert queued_task.status == "queued"
    claimed = await repository.claim_next_task("deep-research-worker-regression")
    assert claimed is not None
    assert claimed.id == task.id
    assert claimed.status == "running"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["cancelled", "failed"])
async def test_timeout_intent_survives_terminal_projection_and_duplicate_delivery(test_session_maker, sample_thread, status):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    await repository.set_task_runtime_status(task.id, "cancelling", reason="active_runtime_wake_limit", cancellation_request={
        "effective_limit_seconds": 600, "elapsed_seconds": 600.1, "timeout_source": "task_worker_wake",
    })
    pending = await repository.get_task(task.id)
    assert pending.status == "cancelling"
    await repository.record_cancellation_confirmation_failure(
        task.id, run.id, error={"code": "runtime_transport_error", "retryable": True},
    )
    assert (await repository.get_task(task.id)).status == "cancelling"
    assert (await repository.get_task_run(task.id)).run_metadata_json["cancellation_request"]["runtime_confirmation"] == "pending"
    event = create_runtime_event(event_id="confirmed-terminal", run_id=run.id, sequence=1, kind=f"run.{status}", payload={"status": status})
    for _ in range(2):
        await repository.finalize_task_run(
            task.id, run.id, run_status=status, task_status=status,
            metrics={"model_calls": 3}, error={"code": "provider_failed"} if status == "failed" else None,
            debug_trace={}, terminal_reason="provider_failed" if status == "failed" else "run_cancelled",
            terminal_event=event,
        )
    task = await repository.get_task(task.id)
    stored_run = await repository.get_task_run(task.id)
    assert task.status == status
    assert task.terminal_reason == ("active_runtime_wake_limit" if status == "cancelled" else "provider_failed")
    assert task.config_json["limits"]["wake_limit_seconds"] == 600
    assert stored_run.metrics_json["model_calls"] == 3
    assert stored_run.run_metadata_json["cancellation_request"]["runtime_confirmation"] == (
        "confirmed" if status == "cancelled" else "terminal_before_cancellation"
    )
    events = await repository.list_events(task.id, agent_run_id=run.id)
    assert sum(event.terminal for event in events) == 1
    assert any(event.event_type == "run.cancel_requested" and event.payload_json["effective_limit_seconds"] == 600 for event in events)


def _plan(*todo_ids: str) -> dict:
    return {
        "objective": "Research safely",
        "success_criteria": ["Produce an evidence-backed answer"],
        "assumptions": [],
        "constraints": [],
        "plan_repair_warnings": [],
        "todos": [
            {
                "id": todo_id,
                "title": f"Research {todo_id}",
                "description": f"Collect evidence for {todo_id}",
                "completion_criteria": f"Evidence for {todo_id} is recorded",
                "dependency_ids": [],
                "priority": 50,
                "required": True,
                "evidence_expectations": [],
                "requires_thread_capture": False,
                "profile_id": "document_researcher",
            }
            for todo_id in todo_ids
        ],
    }


def _delta(
    *, run_id: str, operation_id: str, event_id: str, task_version: int,
    plan_revision: int, plan: dict | None, todos: tuple[dict, ...],
    budget_calls: int, interrupt: dict,
) -> TaskOrchestrationDelta:
    budget = initial_budget_state({"max_model_calls": 10})
    budget["tranche_usage"]["model_calls"] = budget_calls
    budget["lifetime_usage"]["model_calls"] = budget_calls
    return TaskOrchestrationDelta(
        event_id=event_id,
        attempt_id=f"{run_id}:attempt:1",
        operation_id=operation_id,
        idempotency_key=f"delta:{operation_id}:{event_id}",
        observed_task_version=task_version,
        observed_plan_revision=plan_revision,
        plan_changes=(RuntimePlanChange(
            runtime_revision=plan_revision + 1,
            parent_runtime_revision=plan_revision,
            acknowledged_product_revision=plan_revision,
            reason="runtime_projection",
            planner_visit=plan_revision + 1,
            plan=plan,
        ),) if plan is not None else (),
        todo_changes=todos,
        subagent_changes=tuple(
            {
                "todo_id": value["id"],
                "profile_id": "document_researcher",
                "attempt": 1,
                "status": "completed",
            }
            for value in todos
            if value.get("status") == "completed"
        ),
        budget_usage=budget,
        pending_interrupt=interrupt,
        result={
            "status": (
                "awaiting_human"
                if interrupt.get("operation") == "set"
                else (
                    "running"
                    if any(
                        str(value.get("status") or "") in NON_TERMINAL_TODO_STATUSES
                        for value in todos
                    )
                    else "completed"
                )
            ),
        },
    )


def test_budget_projection_merges_late_cumulative_snapshots_monotonically():
    current = initial_budget_state({"max_model_calls": 10})
    current["tranche_usage"]["elapsed_active_ms"] = 1_000
    current["lifetime_usage"]["elapsed_active_ms"] = 1_000
    incoming = initial_budget_state({"max_model_calls": 10})
    incoming["tranche_usage"]["elapsed_active_ms"] = 400
    incoming["lifetime_usage"]["elapsed_active_ms"] = 400

    merged = _merge_budget(current, incoming, {"max_model_calls": 10})

    assert merged["tranche_usage"]["elapsed_active_ms"] == 1_000
    assert merged["lifetime_usage"]["elapsed_active_ms"] == 1_000


def test_budget_projection_resets_tranche_but_preserves_lifetime_snapshot():
    current = initial_budget_state({"max_model_calls": 10})
    current["tranche_index"] = 1
    current["tranche_usage"]["elapsed_active_ms"] = 1_000
    current["lifetime_usage"]["elapsed_active_ms"] = 1_000
    incoming = initial_budget_state({"max_model_calls": 10})
    incoming["tranche_index"] = 2
    incoming["tranche_usage"]["elapsed_active_ms"] = 100
    incoming["lifetime_usage"]["elapsed_active_ms"] = 1_100

    merged = _merge_budget(
        current,
        incoming,
        {"max_model_calls": 10},
        authorized_tranche_increment=True,
    )

    assert merged["tranche_usage"]["elapsed_active_ms"] == 100
    assert merged["lifetime_usage"]["elapsed_active_ms"] == 1_100


@pytest.mark.asyncio
async def test_projection_applies_multiple_boundaries_and_exact_replay(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    first = _delta(
        run_id=run.id,
        operation_id="start-command",
        event_id=f"{run.id}:attempt:1:operation:start-command:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "completed", "progress": 100},),
        budget_calls=1,
        interrupt={
            "operation": "set",
            "value": {
                "interrupt_id": "review-1",
                "type": "budget_review",
                "kind": "interrupt",
                "status": "pending",
                "response_operation": "task.budget_review.respond",
                "allowed_actions": ["continue", "steer", "accept_partial"],
                "resume_version": 1,
            },
        },
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=first)
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=first)

    task = await repository.get_task(task.id)
    assert task is not None
    second = _delta(
        run_id=run.id,
        operation_id="resume-command",
        event_id=f"{run.id}:attempt:1:operation:resume-command:result",
        task_version=task.version,
        plan_revision=1,
        plan=_plan("evidence-a", "evidence-b"),
        todos=(
            {"id": "evidence-a", "status": "running", "progress": 5},
            {"id": "evidence-b", "status": "pending", "progress": 0},
        ),
        budget_calls=2,
        interrupt={"operation": "clear"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=second)

    todos = {value.id: value for value in await repository.list_todos(task.id)}
    refreshed = await repository.get_task(task.id)
    async with test_session_maker() as session:
        ledger = list((await session.execute(
            select(AgentTaskRuntimeDelta).where(AgentTaskRuntimeDelta.task_id == task.id)
        )).scalars().all())
        stored_run = await session.get(AgentRun, run.id)
    assert len(ledger) == 2
    assert todos["evidence-a"].status == "completed"
    assert todos["evidence-b"].status == "pending"
    assert refreshed is not None
    assert refreshed.budgets_json["lifetime_usage"]["model_calls"] == 2
    assert stored_run is not None and stored_run.pending_interrupt_json == {}


@pytest.mark.asyncio
async def test_projection_accepts_manual_user_subagent_attempt_beyond_max_attempts(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    step_failure_interrupt = {
        "type": "task_step_failure",
        "kind": "pause",
        "status": "pending",
        "response_operation": "run.resume",
        "allowed_actions": ["retry", "cancel"],
        "resume_version": 1,
        "step_failure": {"step_kind": "todo", "todo_id": "todo-fail", "error_code": "model_output_retries_exhausted"},
    }
    setup = _delta(
        run_id=run.id,
        operation_id="todo-failed",
        event_id=f"{run.id}:attempt:1:operation:todo-failed:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("todo-fail"),
        todos=({"id": "todo-fail", "status": "failed", "attempt": 2, "progress": 0},),
        budget_calls=1,
        interrupt={"operation": "set", "value": step_failure_interrupt},
    )
    setup = replace(setup, result={"status": "awaiting_human"})
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=setup)
    task = await repository.get_task(task.id)
    manual_retry = replace(
        setup,
        event_id=f"{run.id}:attempt:1:operation:manual-retry:result",
        operation_id="manual-retry",
        idempotency_key=f"delta:manual-retry:{run.id}",
        observed_task_version=task.version,
        observed_plan_revision=1,
        plan_changes=(),
        todo_changes=(
            {
                "id": "todo-fail",
                "status": "pending",
                "attempt": 3,
                "manual_step_failure_retry": True,
            },
        ),
        subagent_changes=(),
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=manual_retry)
    task = await repository.get_task(task.id)
    dispatch = replace(
        manual_retry,
        event_id=f"{run.id}:attempt:1:operation:manual-retry-dispatch:result",
        operation_id="manual-retry-dispatch",
        idempotency_key=f"delta:manual-retry-dispatch:{run.id}",
        observed_task_version=task.version,
        todo_changes=(),
        subagent_changes=(
            {
                "todo_id": "todo-fail",
                "profile_id": "document_researcher",
                "attempt": 3,
                "status": "running",
                "manual_step_failure_retry": True,
            },
        ),
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=dispatch)
    todos = {row.id: row for row in await repository.list_todos(task.id)}
    assert todos["todo-fail"].attempt == 3
    assert todos["todo-fail"].status == "running"


@pytest.mark.asyncio
async def test_projection_normalizes_completed_with_warnings_todo_status(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    delta = _delta(
        run_id=run.id,
        operation_id="warnings-todo",
        event_id=f"{run.id}:attempt:1:operation:warnings-todo:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "completed_with_warnings", "progress": 100},),
        budget_calls=1,
        interrupt={"operation": "clear"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=delta)
    todos = await repository.list_todos(task.id)
    assert todos[0].status == "completed"


@pytest.mark.asyncio
async def test_projection_rejects_conflicting_identity_without_partial_state(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    event_id = f"{run.id}:attempt:1:operation:start-command:result"
    first = _delta(
        run_id=run.id,
        operation_id="start-command",
        event_id=event_id,
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "pending"},),
        budget_calls=1,
        interrupt={"operation": "clear"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=first)
    conflicting = replace(first, todo_changes=({"id": "evidence-a", "status": "completed"},))
    with pytest.raises(RuntimeTaskProjectionConflict, match="identity was reused"):
        await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=conflicting)

    todos = await repository.list_todos(task.id)
    async with test_session_maker() as session:
        ledger = list((await session.execute(
            select(AgentTaskRuntimeDelta).where(AgentTaskRuntimeDelta.task_id == task.id)
        )).scalars().all())
    assert len(ledger) == 1
    assert todos[0].status == "pending"


@pytest.mark.asyncio
async def test_result_review_interrupt_includes_visual_prefetch_gap(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    doc_hash = "a" * 32
    visual_gap = (
        f"document_visual_prefetch_failed: Visual inspection failed for {doc_hash} (failed): inspect failed"
    )
    delta = _delta(
        run_id=run.id,
        operation_id="visual-gap-result",
        event_id=f"{run.id}:attempt:1:operation:visual-gap-result:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "completed", "progress": 100},),
        budget_calls=1,
        interrupt={"operation": "clear"},
    )
    delta = replace(delta, result={
        "status": "completed",
        "result_outcome": "completed_with_warnings",
        "warnings": [],
        "incomplete_reasons": [visual_gap],
        "document_visual_inspection": {
            "attempted": True,
            "canvas_emit_enabled": True,
            "document_inspection_enabled": True,
            "records": [{
                "document_id": doc_hash,
                "status": "failed",
                "code": "document_visual_prefetch_failed",
                "message": "inspect failed",
                "visual_assets": [],
            }],
        },
        "task_result": {
            "status": "completed_with_warnings",
            "text": "Report with a visual prefetch failure.",
            "warnings": [],
            "gaps": [visual_gap],
            "usage": {},
        },
    })

    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=delta)

    stored_run = await repository.get_task_run(task.id)
    gaps = stored_run.pending_interrupt_json.get("gaps") or []
    assert any(str(gap).startswith("document_visual_prefetch_failed:") for gap in gaps)


@pytest.mark.asyncio
async def test_warning_result_enters_review_in_the_delta_transaction(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    delta = _delta(
        run_id=run.id,
        operation_id="warning-result",
        event_id=f"{run.id}:attempt:1:operation:warning-result:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "completed", "progress": 100},),
        budget_calls=1,
        interrupt={"operation": "clear"},
    )
    delta = replace(delta, result={
        "status": "completed",
        "result_outcome": "completed_with_warnings",
        "warnings": [{"code": "evidence_critic_issues"}],
        "incomplete_reasons": ["A source remains unverified."],
        "task_result": {
            "status": "completed_with_warnings",
            "text": "A useful provisional report.",
            "warnings": [{"code": "evidence_critic_issues"}],
            "gaps": ["A source remains unverified."],
            "usage": {},
        },
    })

    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=delta)

    refreshed = await repository.get_task(task.id)
    stored_run = await repository.get_task_run(task.id)
    events = await repository.list_events(task.id, agent_run_id=run.id)
    assert refreshed is not None and refreshed.status == "awaiting_approval"
    assert stored_run is not None and stored_run.status == "awaiting_human"
    assert stored_run.pending_interrupt_json["type"] == "incomplete_result_review"
    assert stored_run.pending_interrupt_json["allowed_actions"] == ["accept", "retry_with_input"]
    assert stored_run.pending_interrupt_json.get("provisional_artifact_id")
    assert sum(event.event_type == "interrupt.requested" and (event.source_metadata_json or {}).get("source_event") == "task.result_review_requested" for event in events) == 1
    assert not any(event.terminal for event in events)
    async with test_session_maker() as session:
        finals = list((await session.execute(select(AgentTaskArtifact).where(
            AgentTaskArtifact.task_id == task.id,
            AgentTaskArtifact.kind == "final_report",
        ))).scalars().all())
    assert len(finals) == 1


@pytest.mark.asyncio
async def test_result_gap_projection_accepts_structured_gap_messages(
    test_session_maker, sample_thread,
):
    """Structured gap objects must normalize to the same lines as incomplete_reasons."""
    task, run = await _task_and_run(test_session_maker, sample_thread)
    message = "Sales figures were not found in the document."
    delta = _delta(
        run_id=run.id,
        operation_id="structured-gap",
        event_id=f"{run.id}:attempt:1:operation:structured-gap:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "completed", "progress": 100},),
        budget_calls=1,
        interrupt={"operation": "clear"},
    )
    delta = replace(delta, result={
        "status": "completed",
        "result_outcome": "completed_with_warnings",
        "warnings": [],
        "incomplete_reasons": [message],
        "task_result": {
            "status": "completed_with_warnings",
            "text": "Provisional report.",
            "warnings": [],
            "gaps": [{"code": "MISSING_SALES_FIGURES", "message": message}],
            "usage": {},
        },
    })
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=delta)
    stored_run = await repository.get_task_run(task.id)
    assert stored_run.pending_interrupt_json["gaps"] == [message]


@pytest.mark.asyncio
async def test_warning_result_honors_product_cancel_over_result_review(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    async with test_session_maker() as session:
        async with session.begin():
            stored_task = await session.get(AgentTask, task.id)
            stored_run = await session.get(AgentRun, run.id)
            stored_task.status = "cancelling"
            stored_task.current_phase = "cancelling"
            stored_run.run_metadata_json = {
                **(stored_run.run_metadata_json or {}),
                "cancel_requested": True,
                "cancellation_request": {
                    "reason": "cancelled_by_user",
                    "runtime_confirmation": "pending",
                },
            }
    delta = _delta(
        run_id=run.id,
        operation_id="warning-result-cancel",
        event_id=f"{run.id}:attempt:1:operation:warning-result-cancel:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "completed", "progress": 100},),
        budget_calls=1,
        interrupt={"operation": "clear"},
    )
    delta = replace(delta, result={
        "status": "completed",
        "result_outcome": "completed_with_warnings",
        "warnings": [{"code": "evidence_critic_issues"}],
        "incomplete_reasons": ["A source remains unverified."],
        "task_result": {
            "status": "completed_with_warnings",
            "text": "A useful provisional report.",
            "warnings": [{"code": "evidence_critic_issues"}],
            "gaps": ["A source remains unverified."],
            "usage": {},
        },
    })

    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=delta)

    refreshed = await repository.get_task(task.id)
    stored_run = await repository.get_task_run(task.id)
    assert refreshed is not None and refreshed.status == "cancelled"
    assert refreshed.terminal_reason == "cancelled_by_user"
    assert stored_run is not None and stored_run.status == "cancelled"
    assert stored_run.pending_interrupt_json == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("dimension,usage_key", [("elapsed_active_ms", "active_runtime_ms"), ("model_tokens", "model_tokens")])
@pytest.mark.parametrize("decision", ["continue", "accept_partial", "steer"])
async def test_hermes_time_and_token_exhaustion_share_review_and_linked_continuation(
    test_session_maker, sample_thread, dimension, usage_key, decision,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    async with test_session_maker() as session:
        async with session.begin():
            stored = await session.get(AgentRun, run.id)
            stored.framework = "hermes"
            stored.builder_id = "hermes_agent"
            stored.run_metadata_json = {**stored.run_metadata_json, "runtime_behavior": {
                "continuation_semantics": "linked_run", "preserves_run_id": False,
                "usage_accounting_owner": "runtime", "budget_boundary_owner": "product",
                "artifact_inheritance": "valid_artifacts", "grounding_owner": "product",
                "supports_orchestration_delta": True, "required_input_fields": [],
                "supports_pause_resume": False, "supports_course_correction": True,
            }}
    limit = task.budgets_json["tranche_limits"][dimension]
    usage = {"operation_id": "budget-operation", usage_key: limit, "measured_dimensions": [usage_key]}
    result = {"status": "completed", "text": "Preserved partial evidence.", "warnings": [], "gaps": [], "usage": usage}
    for _ in range(2):
        await apply_neutral_task_completion(
            task_id=task.id, agent_run_id=run.id, operation_id="budget-operation",
            runtime_status="completed", task_result=result,
        )
    task = await repository.get_task(task.id)
    run = await repository.get_task_run(task.id)
    pending = run.pending_interrupt_json
    assert task.status == "awaiting_approval"
    assert pending["type"] == "budget_review"
    assert pending["continuation_semantics"] == "linked_run"
    assert pending["preserves_run_id"] is False
    assert pending["usage"]["exhausted_dimensions"] == [dimension]
    assert set(pending["allowed_actions"]) == {"continue", "accept_partial", "steer"}
    assert pending["provisional_answer"] == result["text"]
    assert task.budgets_json["lifetime_usage"][dimension] == limit
    response = dict(
        run_id=run.id, interrupt_id=pending["interrupt_id"], expected_version=task.version,
        decision=decision, guidance="Focus on remaining gaps" if decision == "steer" else None,
        idempotency_key="review-response",
    )
    updated, duplicate, linked = await repository.respond_to_budget_review(task.id, **response)
    assert not duplicate
    assert linked is (decision != "accept_partial")
    _, duplicate, _ = await repository.respond_to_budget_review(task.id, **response)
    assert duplicate
    if decision == "accept_partial":
        assert updated.status == "completed"
        assert updated.terminal_reason == "completed_with_warnings"
    else:
        assert updated.status == "queued"
        assert updated.budgets_json["tranche_index"] == 2
        assert updated.budgets_json["tranche_usage"][dimension] == 0
        assert updated.budgets_json["lifetime_usage"][dimension] == limit
    assert (await repository.get_task_run(task.id)).status == "completed"


@pytest.mark.asyncio
async def test_hermes_usage_snapshot_is_applied_exactly_once(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    operation_id = "hermes-operation-1"
    usage = {
        "operation_id": operation_id,
        "model_tokens": 93_422,
        "model_calls": None,
        "tool_calls": 4,
        "active_runtime_ms": 165_223,
        "measured_dimensions": ["model_tokens", "tool_calls", "active_runtime_ms"],
    }

    task_result = {
        "status": "completed", "text": "Hermes completed answer.",
        "warnings": [], "gaps": [], "usage": usage,
    }
    await apply_neutral_task_completion(
        task_id=task.id, agent_run_id=run.id, operation_id=operation_id,
        runtime_status="completed", task_result=task_result,
    )
    await apply_neutral_task_completion(
        task_id=task.id, agent_run_id=run.id, operation_id=operation_id,
        runtime_status="completed", task_result=task_result,
    )

    refreshed = await repository.get_task(task.id)
    assert refreshed is not None
    assert refreshed.status == "completed"
    assert refreshed.budgets_json["lifetime_usage"]["model_tokens"] == 93_422
    assert refreshed.budgets_json["lifetime_usage"]["tool_calls"] == 4
    assert refreshed.budgets_json["lifetime_usage"]["elapsed_active_ms"] == 165_223
    assert refreshed.budgets_json["lifetime_usage"]["model_calls"] == 1
    async with test_session_maker() as session:
        records = list((await session.execute(select(AgentRuntimeOperation).where(
            AgentRuntimeOperation.run_id == run.id,
            AgentRuntimeOperation.operation == "task.completion.project",
        ))).scalars().all())
        terminal_events = list((await session.execute(select(AgentTaskEvent).where(
            AgentTaskEvent.task_id == task.id,
            AgentTaskEvent.agent_run_id == run.id,
            AgentTaskEvent.terminal.is_(True),
        ))).scalars().all())
    assert len(records) == 1
    assert records[0].result_json["usage_fingerprint"]
    assert len(terminal_events) == 1


@pytest.mark.asyncio
async def test_neutral_completion_with_warnings_persists_final_report(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    operation_id = "warn-complete"
    await apply_neutral_task_completion(
        task_id=task.id,
        agent_run_id=run.id,
        operation_id=operation_id,
        runtime_status="completed_with_warnings",
        task_result={
            "status": "completed_with_warnings",
            "text": "# Final report\n\nEvidence summary.",
            "warnings": [{"code": "grounding_requirement_unsatisfied"}],
            "gaps": ["Required document evidence was not established."],
            "usage": {"operation_id": operation_id, "tool_calls": 1, "measured_dimensions": ["tool_calls"]},
        },
    )
    refreshed = await repository.get_task(task.id)
    stored_run = await repository.get_task_run(task.id)
    assert refreshed is not None and refreshed.status == "awaiting_approval"
    assert refreshed.terminal_reason == "incomplete_result"
    assert stored_run is not None and stored_run.pending_interrupt_json.get("provisional_artifact_id")
    async with test_session_maker() as session:
        finals = list((await session.execute(select(AgentTaskArtifact).where(
            AgentTaskArtifact.task_id == task.id,
            AgentTaskArtifact.kind == "final_report",
        ))).scalars().all())
    assert len(finals) == 1
    assert finals[0].byte_size > 0


@pytest.mark.asyncio
async def test_projection_translates_artifacts_and_accounts_for_bytes(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    initial = _delta(
        run_id=run.id,
        operation_id="start-command",
        event_id=f"{run.id}:attempt:1:operation:start-command:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "pending"},),
        budget_calls=1,
        interrupt={"operation": "clear"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=initial)
    task = await repository.get_task(task.id)
    assert task is not None
    content = "bounded runtime evidence"
    runtime_artifact_id = "runtime:artifact-1"
    budget = initial_budget_state({"max_model_calls": 10})
    budget["tranche_usage"]["model_calls"] = 1
    budget["lifetime_usage"]["model_calls"] = 1
    budget["lifetime_usage"]["artifact_bytes"] = len(content.encode())
    delta = TaskOrchestrationDelta(
        event_id=f"{run.id}:attempt:1:operation:continue-command:result",
        attempt_id=f"{run.id}:attempt:1",
        operation_id="continue-command",
        idempotency_key="delta:continue-command:artifact",
        observed_task_version=task.version,
        observed_plan_revision=1,
        todo_changes=({
            "id": "evidence-a",
            "status": "completed",
            "progress": 100,
            "artifact_ids": [runtime_artifact_id],
        },),
        artifacts=({
            "artifact_id": runtime_artifact_id,
            "kind": "intermediate_report",
            "content": content,
            "todo_id": "evidence-a",
            "media_type": "text/plain",
        },),
        budget_usage=budget,
        pending_interrupt={"operation": "clear"},
        result={"status": "completed", "final_artifact_id": runtime_artifact_id},
    )
    artifact_map = await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=delta)

    product_artifact_id = artifact_map[runtime_artifact_id]
    todos = await repository.list_todos(task.id)
    refreshed = await repository.get_task(task.id)
    async with test_session_maker() as session:
        artifact = await session.get(AgentTaskArtifact, product_artifact_id)
        stored_run = await session.get(AgentRun, run.id)
    assert artifact is not None and artifact.sha256
    assert todos[0].artifact_ids_json == [product_artifact_id]
    assert refreshed is not None
    assert refreshed.budgets_json["lifetime_usage"]["artifact_bytes"] == len(content.encode())
    assert stored_run is not None
    assert stored_run.run_metadata_json["orchestration_result"]["final_artifact_id"] == product_artifact_id


@pytest.mark.asyncio
async def test_redirect_projects_intermediate_plan_before_retained_artifact(
    test_session_maker, sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    initial = _delta(
        run_id=run.id, operation_id="start", event_id=f"{run.id}:attempt:1:operation:start:result",
        task_version=task.version, plan_revision=0, plan=_plan("T1"),
        todos=({"id": "T1", "status": "completed", "progress": 100},),
        budget_calls=1, interrupt={"operation": "clear"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=initial)
    task = await repository.get_task(task.id)
    assert task is not None
    correction_id = str(uuid.uuid4())
    command = AgentTaskCommand(
        task_id=task.id, action="steer", idempotency_key="redirect-projection",
        expected_version=task.version, status="accepted",
        result_json={
            "correction": {
                "correction_id": correction_id, "id": correction_id,
                "operation_id": "redirect-command",
                "instruction": "Focus on open-source security controls.",
                "scope": "remaining_work", "status": "accepted",
            },
            "delivery_mode": "same_run_safe_boundary", "delivery_state": "accepted",
            "source_run_id": run.id,
        },
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(command)
    content = "research completed before redirect"
    budget = initial_budget_state({"max_model_calls": 10})
    budget["tranche_usage"]["model_calls"] = 3
    budget["lifetime_usage"]["model_calls"] = 3
    budget["lifetime_usage"]["artifact_bytes"] = len(content.encode())
    redirected = TaskOrchestrationDelta(
        event_id=f"{run.id}:attempt:1:operation:redirect:result",
        attempt_id=f"{run.id}:attempt:1", operation_id="redirect",
        idempotency_key="delta:redirect:lineage", observed_task_version=task.version,
        observed_plan_revision=1,
        plan_changes=(
            RuntimePlanChange(
                runtime_revision=2, parent_runtime_revision=1,
                acknowledged_product_revision=1, reason="bounded_replan", planner_visit=2,
                plan=_plan("T2"),
            ),
            RuntimePlanChange(
                runtime_revision=3, parent_runtime_revision=2,
                acknowledged_product_revision=1, reason="course_correction", planner_visit=3,
                plan=_plan("redirected-open-source"), correction_ids=(correction_id,),
            ),
        ),
        todo_changes=(
            {"id": "T1", "status": "completed", "progress": 100},
            {"id": "T2", "status": "completed", "progress": 100, "artifact_ids": ["runtime:T2"]},
            {"id": "redirected-open-source", "status": "completed", "progress": 100},
        ),
        budget_usage=budget,
        artifacts=({
            "artifact_id": "runtime:T2", "kind": "intermediate_report", "content": content,
            "todo_id": "T2", "media_type": "text/plain",
        },),
        pending_interrupt={"operation": "clear"}, result={"status": "completed"},
        correction_outcomes=(RuntimeCourseCorrectionOutcome(
            correction_id=correction_id, operation_id=command.id, state="satisfied",
            runtime_plan_revision=3, todo_ids=("redirected-open-source",),
            explanation="The redirected security comparison was completed.",
        ),),
    )

    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=redirected)

    plans = await repository.list_plans(task.id)
    todos = {value.id: value for value in await repository.list_todos(task.id)}
    assert [value.revision for value in plans] == [1, 2, 3]
    assert todos["T2"].status == "completed"
    assert todos["T2"].artifact_ids_json
    async with test_session_maker() as session:
        stored_command = await session.get(AgentTaskCommand, command.id)
    assert stored_command.status == "completed"
    assert stored_command.result_json["delivery_state"] == "satisfied"


@pytest.mark.asyncio
async def test_result_review_retry_plan_delta_without_steer_command_does_not_conflict(
    test_session_maker, sample_thread,
):
    """Regression: follow-up steering must not inject synthetic result-review correction ids into runtime deltas."""
    task, run = await _task_and_run(test_session_maker, sample_thread)
    review_key = "review-key-1"
    async with test_session_maker() as session:
        async with session.begin():
            row = await session.get(AgentTask, task.id, with_for_update=True)
            config = dict(row.config_json or {})
            config["result_review_context"] = [{
                "source_run_id": run.id,
                "followup_input": "Focus on the PDF only.",
                "idempotency_key": review_key,
            }]
            replace_jsonb_field(row, "config_json", config)
    linked_run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json={"schema_version": 1},
        run_metadata_json={
            "run_kind": "agent_task",
            "result_review_source_run_id": run.id,
            "result_review_idempotency_key": review_key,
        },
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(linked_run)
    linked_run = await repository.attach_run(task.id, linked_run, parent_run_id=run.id)
    task = await repository.get_task(task.id)
    assert task is not None
    delta = TaskOrchestrationDelta(
        event_id=f"{linked_run.id}:attempt:2:operation:start:result",
        attempt_id=f"{linked_run.id}:attempt:2",
        operation_id="start",
        idempotency_key=f"delta:{linked_run.id}:attempt:2:start",
        observed_task_version=task.version,
        observed_plan_revision=0,
        plan_changes=(
            RuntimePlanChange(
                runtime_revision=1,
                parent_runtime_revision=0,
                acknowledged_product_revision=0,
                reason="course_correction",
                planner_visit=1,
                plan=_plan("pdf-focus"),
                correction_ids=(),
            ),
        ),
        todo_changes=({"id": "pdf-focus", "status": "pending", "progress": 0},),
        budget_usage=initial_budget_state({"max_model_calls": 10}),
        pending_interrupt={"operation": "clear"},
        result={"status": "running"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=linked_run.id, delta=delta)


@pytest.mark.asyncio
async def test_deep_task_canvas_chat_turn_is_idempotent(test_session_maker, sample_thread, monkeypatch):
    from app.db import get_thread_messages
    from app.services.agent_task_canvas_chat import ensure_deep_task_canvas_chat_turn
    from app.services.embedding_model_service import EmbeddingModelUnavailableError

    task, run = await _task_and_run(test_session_maker, sample_thread)
    monkeypatch.setattr(
        "app.services.agent_task_chat_publish.require_thread_embedding_ready",
        AsyncMock(side_effect=EmbeddingModelUnavailableError("skip indexing")),
    )
    canvas_id = str(uuid.uuid4())
    first = await ensure_deep_task_canvas_chat_turn(
        task_id=task.id,
        agent_run_id=run.id,
        thread_id=sample_thread.id,
        canvas_id=canvas_id,
        title="Research canvas",
        summary="Key findings summary.",
    )
    second = await ensure_deep_task_canvas_chat_turn(
        task_id=task.id,
        agent_run_id=run.id,
        thread_id=sample_thread.id,
        canvas_id=canvas_id,
        title="Research canvas",
        summary="Key findings summary.",
    )
    assert first is not None and first["duplicate"] is False
    assert second is not None and second["duplicate"] is True
    assert first["chat_turn_id"] == second["chat_turn_id"]
    messages = await get_thread_messages(sample_thread.id)
    assert len(messages) == 2
    assert all(message.metadata.get("published_from_task") is True for message in messages)


@pytest.mark.asyncio
async def test_projection_recovery_preserves_native_tool_interruption():
    from app.runtime.catalog import result_to_product_payload
    from app.services.agent_task_runtime import _invoke_task_runtime
    from runtime_protocol.contracts import AgentRuntimeResult

    pending = {"interrupt_id": "tool-1", "type": "tool_approval", "response_operation": "run.approval.respond"}
    delta = TaskOrchestrationDelta(
        event_id="pause-1", attempt_id="attempt-1", operation_id="start-1", idempotency_key="pause-1",
        observed_task_version=1, observed_plan_revision=0,
        pending_interrupt={"operation": "set", "value": pending}, result={"status": "awaiting_human"},
    )
    wire = AgentRuntimeResult(status="awaiting_human", interruption=pending, orchestration_delta=delta)
    run = SimpleNamespace(run_metadata_json={"projection": {"runtime_result": result_to_product_payload(wire)}})
    recovered = await _invoke_task_runtime(
        adapter=None, definition=None, run=run, runtime_request=None, runtime_context=None,
        runtime_event_sink=None, repository=None, registry=None,
    )
    assert recovered.interruption == pending
    assert recovered.orchestration_delta.pending_interrupt["value"] == recovered.interruption
    assert recovered.task_result is None


@pytest.mark.asyncio
async def test_failed_runtime_delta_persists_structured_error(test_session_maker, sample_thread):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    error = {
        "code": "hermes_upstream_error",
        "safe_message": "HTTP 404 — Not Found | OpenRouter",
        "retryable": False,
    }
    delta = TaskOrchestrationDelta(
        event_id=f"{run.id}:attempt:1:operation:start:result",
        attempt_id=f"{run.id}:attempt:1",
        operation_id="start",
        idempotency_key=f"task-delta:{run.id}:fail",
        observed_task_version=task.version,
        observed_plan_revision=0,
        pending_interrupt={"operation": "clear"},
        result={
            "status": "failed",
            "warnings": [],
            "incomplete_reasons": [],
            "result_outcome": "failed",
            "error": error,
            "task_result": {
                "status": "failed",
                "text": "",
                "warnings": [],
                "gaps": [],
                "error": error,
            },
        },
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=delta)
    stored_run = await repository.get_task_run(task.id)
    stored_task = await repository.get_task(task.id)
    assert stored_run.status == "failed"
    assert stored_run.error_json["code"] == "hermes_upstream_error"
    assert "OpenRouter" in stored_run.error_json["safe_message"]
    assert stored_task.terminal_reason == "hermes_upstream_error"


def test_timeline_run_error_falls_back_to_debug_diagnostics():
    from app.services.agent_task_presentation import timeline_run_error

    run = SimpleNamespace(
        error_json={},
        debug_trace_json={
            "diagnostics": {
                "summary": {
                    "code": "hermes_upstream_error",
                    "message": "HTTP 404 — Not Found | OpenRouter",
                    "retryable": False,
                    "location": {"operation_id": "hermes_session"},
                }
            }
        },
    )
    error = timeline_run_error(run)
    assert error["code"] == "hermes_upstream_error"
    assert "OpenRouter" in error["safe_message"]


def test_enrich_result_gaps_labels_todo_ids():
    gaps = _enrich_result_gaps(
        {},
        ["todo-1", "Web benchmarks were requested but web search is off for this task."],
        {"plan_todos": [{"id": "todo-1", "title": "Gather live web evidence"}]},
    )
    assert gaps[0] == "Gather live web evidence (todo-1)"


def test_result_review_body_canvas_missing_mentions_continue_with_guidance():
    body = _result_review_body(
        {},
        [],
        ["research_canvas_unpublished: Required research canvas was not published for this run."],
    )
    assert "Continue with guidance" in body
    assert "Finish with guidance" not in body


def test_result_review_body_mentions_budget_and_issues():
    budget = initial_budget_state({"max_model_calls": 3, "max_model_tokens": 1000, "max_tool_calls": 10, "max_active_runtime_ms": 60000})
    budget["tranche_usage"]["model_calls"] = 3
    body = _result_review_body(budget, [{"code": "evidence_critic_issues"}], ["gap"])
    assert "Research budget for model calls" in body
    assert "continue with guidance" in body
    assert _result_review_title(budget) == "Research budget reached"
    assert _result_review_trigger(budget) == "budget"
    assert _result_review_title({}) == "Review incomplete result"
    assert "1 unverified claim" in _result_review_body({}, [{"code": "x"}], [])
