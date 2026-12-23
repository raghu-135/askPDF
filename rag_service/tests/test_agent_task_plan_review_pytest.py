from __future__ import annotations

import pytest

from app.db.enums import AgentRunStatus
from app.db.jsonb_utils import replace_jsonb_field
from app.models.deep_research import AgentTaskStatus
from app.product_orchestration.interrupts import rewrite_runtime_plan_review_interrupt
from app.services import agent_task_repository as repository
from app.services.agent_task_repository import AgentTaskConflict
from test_agent_task_runtime_projection_pytest import _task_and_run


def test_conflict_maps_plan_review_400_codes():
    from app.api.agent_tasks import _conflict

    error = _conflict(AgentTaskConflict("plan_invalid", "bad plan"))
    assert error.status_code == 400


def test_rewrite_runtime_plan_review_interrupt_normalizes_contract():
    pending = rewrite_runtime_plan_review_interrupt(
        {
            "type": "plan_review",
            "response_operation": "run.resume",
            "title": "Review research plan",
        },
        plan_revision=2,
        content_hash="abc",
        todo_count=3,
        reason="initial",
    )
    assert pending["response_operation"] == "task.plan_review.respond"
    assert pending["allowed_actions"] == ["accept", "accept_edited", "revise"]
    assert pending["plan_revision"] == 2


@pytest.mark.asyncio
async def test_schedule_ready_todos_empty_while_plan_review_pending(test_session_maker, sample_thread):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    async with test_session_maker() as session:
        async with session.begin():
            from app.db.models_sqlmodel import AgentRun, AgentTask

            stored_task = await session.get(AgentTask, task.id)
            stored_run = await session.get(AgentRun, run.id)
            stored_task.status = AgentTaskStatus.AWAITING_APPROVAL.value
            stored_task.current_phase = "plan_review"
            stored_task.active_run_id = run.id
            replace_jsonb_field(stored_run, "pending_interrupt_json", {
                "interrupt_id": "plan-review:run",
                "type": "plan_review",
                "response_operation": "task.plan_review.respond",
                "status": "pending",
                "allowed_actions": ["accept", "accept_edited", "revise"],
                "plan_revision": 1,
                "content_hash": "hash",
                "todo_count": 1,
                "reason": "initial",
            })

    ready = await repository.schedule_ready_todos(task.id, limit=2)
    assert ready == []


@pytest.mark.asyncio
async def test_plan_review_respond_accept(test_session_maker, sample_thread):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    async with test_session_maker() as session:
        async with session.begin():
            from app.db.models_sqlmodel import AgentRun, AgentTask

            stored_task = await session.get(AgentTask, task.id)
            stored_run = await session.get(AgentRun, run.id)
            stored_task.status = AgentTaskStatus.AWAITING_APPROVAL.value
            stored_task.current_phase = "plan_review"
            stored_task.active_run_id = run.id
            stored_run.status = AgentRunStatus.AWAITING_HUMAN.value
            replace_jsonb_field(stored_run, "pending_interrupt_json", {
                "interrupt_id": "plan-review:run",
                "type": "plan_review",
                "response_operation": "task.plan_review.respond",
                "status": "pending",
                "allowed_actions": ["accept", "accept_edited", "revise"],
                "plan_revision": 1,
            })

    task = await repository.get_task(task.id)
    updated, duplicate = await repository.respond_to_plan_review(
        task.id,
        run_id=run.id,
        interrupt_id="plan-review:run",
        expected_version=task.version,
        decision="accept",
        plan=None,
        guidance=None,
        idempotency_key="accept-plan",
    )
    assert duplicate is False
    assert updated.status == AgentTaskStatus.QUEUED.value
    refreshed_run = await repository.get_task_run(task.id)
    assert refreshed_run is not None
    assert refreshed_run.status == AgentRunStatus.RUNNING.value
    assert refreshed_run.pending_interrupt_json["status"] == "resolved"


@pytest.mark.asyncio
async def test_plan_review_rejects_without_pending(test_session_maker, sample_thread):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    with pytest.raises(AgentTaskConflict) as conflict:
        await repository.respond_to_plan_review(
            task.id,
            run_id=run.id,
            interrupt_id="missing",
            expected_version=task.version,
            decision="accept",
            plan=None,
            guidance=None,
            idempotency_key="missing",
        )
    assert conflict.value.code in {
        "plan_review_not_pending",
        "plan_review_identity_mismatch",
    }