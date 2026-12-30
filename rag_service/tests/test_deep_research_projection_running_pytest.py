from __future__ import annotations

import pytest
from sqlalchemy.future import select

from app.db.models_sqlmodel import AgentRun, AgentTaskTodo
from app.services import agent_task_repository as repository
from app.db.enums import AgentRunStatus
from app.models.deep_research import AgentTaskStatus
from app.services.agent_task_runtime_projection import apply_runtime_task_delta
from runtime_protocol.contracts import TaskOrchestrationDelta


@pytest.mark.asyncio
async def test_projection_marks_todo_running_from_subagent_change(test_session_maker, sample_thread):
    from rag_service.tests.test_agent_task_runtime_projection_pytest import _delta, _plan, _task_and_run

    task, run = await _task_and_run(test_session_maker, sample_thread)
    initial = _delta(
        run_id=run.id,
        operation_id="start-command",
        event_id=f"{run.id}:attempt:1:operation:start-command:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "pending", "progress": 0},),
        budget_calls=1,
        interrupt={"operation": "clear"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=initial)
    task = await repository.get_task(task.id)
    delta = TaskOrchestrationDelta(
        event_id=f"{run.id}:attempt:1:operation:dispatch:result",
        attempt_id=f"{run.id}:attempt:1",
        operation_id="dispatch",
        idempotency_key="delta:dispatch:1",
        observed_task_version=task.version,
        observed_plan_revision=1,
        subagent_changes=({
            "todo_id": "evidence-a",
            "profile_id": "document_researcher",
            "attempt": 1,
            "status": "running",
            "timeout_ms": 180_000,
        },),
        budget_usage=initial.budget_usage,
        pending_interrupt={"operation": "clear"},
        result={"status": "running"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=delta)
    async with test_session_maker() as session:
        todo = (await session.execute(select(AgentTaskTodo).where(
            AgentTaskTodo.task_id == task.id,
            AgentTaskTodo.id == "evidence-a",
        ))).scalar_one()
    assert todo.status == "running"


@pytest.mark.asyncio
async def test_projection_blocks_clean_completion_while_todo_running(test_session_maker, sample_thread):
    from rag_service.tests.test_agent_task_runtime_projection_pytest import _delta, _plan, _task_and_run

    task, run = await _task_and_run(test_session_maker, sample_thread)
    initial = _delta(
        run_id=run.id,
        operation_id="start-command",
        event_id=f"{run.id}:attempt:1:operation:start-command:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("evidence-a"),
        todos=({"id": "evidence-a", "status": "pending", "progress": 0},),
        budget_calls=1,
        interrupt={"operation": "clear"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=initial)
    task = await repository.get_task(task.id)
    running = TaskOrchestrationDelta(
        event_id=f"{run.id}:attempt:1:operation:dispatch:result",
        attempt_id=f"{run.id}:attempt:1",
        operation_id="dispatch",
        idempotency_key="delta:dispatch:running",
        observed_task_version=task.version,
        observed_plan_revision=1,
        subagent_changes=({
            "todo_id": "evidence-a",
            "profile_id": "document_researcher",
            "attempt": 1,
            "status": "running",
            "timeout_ms": 180_000,
        },),
        budget_usage=initial.budget_usage,
        pending_interrupt={"operation": "clear"},
        result={"status": "running"},
    )
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=running)
    task = await repository.get_task(task.id)
    complete = TaskOrchestrationDelta(
        event_id=f"{run.id}:attempt:1:operation:complete:result",
        attempt_id=f"{run.id}:attempt:1",
        operation_id="complete",
        idempotency_key="delta:complete:running-block",
        observed_task_version=task.version,
        observed_plan_revision=1,
        budget_usage=initial.budget_usage,
        pending_interrupt={"operation": "clear"},
        result={"status": "completed", "text": "Answer without gaps or warnings."},
    )
    async with test_session_maker() as session:
        todo_row = (await session.execute(select(AgentTaskTodo).where(
            AgentTaskTodo.task_id == task.id,
            AgentTaskTodo.id == "evidence-a",
        ))).scalar_one()
        assert todo_row.status == "running"
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=complete)
    task = await repository.get_task(task.id)
    assert task.status == AgentTaskStatus.FAILED.value
    async with test_session_maker() as session:
        stored_run = await session.get(AgentRun, run.id)
    assert stored_run is not None
    assert stored_run.status == AgentRunStatus.FAILED.value
    assert stored_run.error_json.get("code") == "deep_research_incomplete_todos"