import uuid
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from app.api import agent_tasks
from app.db.models_sqlmodel import AgentRun, AgentTaskCommand
from app.models.deep_research import AgentTaskStatus
from app.services import agent_task_repository as repository
from runtime_protocol.errors import RuntimeError as AgentRuntimeError


def _task_config() -> dict:
    return {
        "llm_model": "openai/gpt-4.1-mini",
        "context_window": 32768,
        "web_search_mode": "off",
        "browser_access_mode": "off",
        "enabled_profiles": ["document_researcher"],
    }


STEP_FAILURE_INTERRUPT = {
    "status": "pending",
    "type": "task_step_failure",
    "kind": "pause",
    "interrupt_id": "int-retry-test",
    "resume_token": "tok",
    "resume_version": 1,
    "response_operation": "run.resume",
    "allowed_actions": ["retry", "cancel"],
    "step_failure": {
        "step_kind": "todo",
        "todo_id": "todo-fail",
        "step_id": "todo-fail",
        "error_code": "model_output_retries_exhausted",
        "error_message": "Model output retries exhausted",
        "attempts": [{"attempt": 1, "validation_errors": ["bad output"]}],
        "model_output_retry": {"max_retries": 2, "attempts": [{"attempt": 1, "validation_errors": ["bad output"]}]},
    },
}


async def _awaiting_step_failure_task(test_session_maker, sample_thread):
    from app.db.models_sqlmodel import AgentWorkflow

    async with test_session_maker() as session:
        async with session.begin():
            session.add(
                AgentWorkflow(
                    id="deep_research_agent",
                    name="Deep research retry test",
                    description="retry test",
                    visibility="builtin",
                    is_builtin=True,
                    framework="langgraph",
                    builder_id="langgraph_graph",
                    spec_json={"schema_version": 1, "workflow_id": "deep_research_agent"},
                )
            )
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=None,
        workflow_id="deep_research_agent",
        objective="Retry command test",
        idempotency_key=str(uuid.uuid4()),
        config=_task_config(),
    )
    run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json={"schema_version": 1},
        run_metadata_json={"run_kind": "agent_task"},
        pending_interrupt_json=dict(STEP_FAILURE_INTERRUPT),
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run)
    run = await repository.attach_run(task.id, run)
    await repository.set_task_runtime_status(task.id, AgentTaskStatus.AWAITING_APPROVAL.value)
    task = await repository.get_task(task.id)
    assert task is not None
    return task, run


@pytest.mark.asyncio
async def test_step_failure_retry_resume_failure_leaves_no_command_then_retries(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    task, run = await _awaiting_step_failure_task(test_session_maker, sample_thread)
    attempts = {"count": 0}

    async def flaky_resume(*_args, **_kwargs):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise AgentRuntimeError("runtime_transport_error", "down", retryable=True)

    monkeypatch.setattr(agent_tasks, "AgentRunService", lambda: type("Svc", (), {"resume_agent_run": flaky_resume})())
    monkeypatch.setattr(agent_tasks, "_owned_task", AsyncMock(return_value=task))
    monkeypatch.setattr(agent_tasks, "_require_task_capability", AsyncMock())
    monkeypatch.setattr(agent_tasks, "_task_payload", AsyncMock(side_effect=lambda value: {"id": value.id, "status": value.status}))

    with pytest.raises(HTTPException) as first_error:
        await agent_tasks.command_agent_task(
            task.id,
            "retry",
            agent_tasks.AgentTaskCommandRequest(expected_version=task.version),
            thread_id=task.thread_id,
            idempotency_key="retry-flaky",
        )
    assert first_error.value.status_code == 503

    async with test_session_maker() as session:
        stored = (
            await session.execute(
                select(AgentTaskCommand).where(
                    AgentTaskCommand.task_id == task.id,
                    AgentTaskCommand.idempotency_key == "retry-flaky",
                )
            )
        ).scalar_one_or_none()
    assert stored is None

    task = await repository.get_task(task.id)
    result = await agent_tasks.command_agent_task(
        task.id,
        "retry",
        agent_tasks.AgentTaskCommandRequest(expected_version=task.version),
        thread_id=task.thread_id,
        idempotency_key="retry-flaky",
    )
    assert result["duplicate"] is False
    assert result["command_id"]

    duplicate = await agent_tasks.command_agent_task(
        task.id,
        "retry",
        agent_tasks.AgentTaskCommandRequest(expected_version=task.version + 1),
        thread_id=task.thread_id,
        idempotency_key="retry-flaky",
    )
    assert duplicate["duplicate"] is True
    assert duplicate["command_id"] == result["command_id"]


@pytest.mark.asyncio
async def test_step_failure_retry_command_projects_manual_attempt_two(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    from dataclasses import replace

    from app.services.agent_task_budgets import initial_budget_state
    from app.services.agent_task_runtime_projection import apply_runtime_task_delta
    from runtime_protocol.contracts import RuntimePlanChange, TaskOrchestrationDelta
    from runtime_protocol.deep_research_todo import NON_TERMINAL_TODO_STATUSES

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
        *,
        run_id: str,
        operation_id: str,
        event_id: str,
        task_version: int,
        plan_revision: int,
        plan: dict | None,
        todos: tuple[dict, ...],
        budget_calls: int,
        interrupt: dict,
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
            plan_changes=(
                (
                    RuntimePlanChange(
                        runtime_revision=plan_revision + 1,
                        parent_runtime_revision=plan_revision,
                        acknowledged_product_revision=plan_revision,
                        reason="runtime_projection",
                        planner_visit=plan_revision + 1,
                        plan=plan,
                    ),
                )
                if plan is not None
                else ()
            ),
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

    task, run = await _awaiting_step_failure_task(test_session_maker, sample_thread)
    failed_pause = _delta(
        run_id=run.id,
        operation_id="todo-failed",
        event_id=f"{run.id}:attempt:1:operation:todo-failed:result",
        task_version=task.version,
        plan_revision=0,
        plan=_plan("todo-fail"),
        todos=(
            {
                "id": "todo-fail",
                "status": "failed",
                "attempt": 1,
                "progress": 0,
                "max_attempts": 2,
                "error": {"code": "model_output_retries_exhausted"},
            },
        ),
        budget_calls=1,
        interrupt={"operation": "set", "value": dict(STEP_FAILURE_INTERRUPT)},
    )
    failed_pause = replace(failed_pause, result={"status": "awaiting_human"})
    await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=failed_pause)
    task = await repository.get_task(task.id)
    resume_calls: list[dict] = []

    async def fake_resume(
        self,
        run_id,
        *,
        interrupt_id,
        action,
        resume_token=None,
        resume_version=None,
        expected_thread_id=None,
        **kwargs,
    ):
        resume_calls.append(
            {
                "run_id": run_id,
                "interrupt_id": interrupt_id,
                "action": action,
                "resume_token": resume_token,
                "resume_version": resume_version,
                "expected_thread_id": expected_thread_id,
            }
        )
        assert action == "retry"
        current = await repository.get_task(task.id)
        assert current is not None
        retry_reset = replace(
            failed_pause,
            event_id=f"{run.id}:attempt:1:operation:retry-reset:result",
            operation_id="retry-reset",
            idempotency_key=f"delta:retry-reset:{run.id}",
            observed_task_version=current.version,
            observed_plan_revision=1,
            plan_changes=(),
            todo_changes=(
                {
                    "id": "todo-fail",
                    "status": "pending",
                    "attempt": 2,
                    "manual_step_failure_retry": True,
                    "error": None,
                    "progress": 0,
                },
            ),
            subagent_changes=(),
            pending_interrupt={"operation": "clear"},
            result={"status": "running"},
        )
        await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=retry_reset)
        dispatch = replace(
            retry_reset,
            event_id=f"{run.id}:attempt:1:operation:retry-dispatch:result",
            operation_id="retry-dispatch",
            idempotency_key=f"delta:retry-dispatch:{run.id}",
            observed_task_version=(await repository.get_task(task.id)).version,
            todo_changes=(),
            subagent_changes=(
                {
                    "todo_id": "todo-fail",
                    "profile_id": "document_researcher",
                    "attempt": 2,
                    "status": "running",
                    "manual_step_failure_retry": True,
                },
            ),
            pending_interrupt={"operation": "clear"},
        )
        await apply_runtime_task_delta(task_id=task.id, agent_run_id=run.id, delta=dispatch)

    monkeypatch.setattr(
        agent_tasks,
        "AgentRunService",
        lambda: type("Svc", (), {"resume_agent_run": fake_resume})(),
    )
    monkeypatch.setattr(agent_tasks, "_require_task_capability", AsyncMock())

    async def owned_task(_task_id, thread_id, **kwargs):
        loaded = await repository.get_task(_task_id)
        assert loaded is not None
        assert loaded.thread_id == thread_id
        return loaded

    monkeypatch.setattr(agent_tasks, "_owned_task", owned_task)

    result = await agent_tasks.command_agent_task(
        task.id,
        "retry",
        agent_tasks.AgentTaskCommandRequest(expected_version=task.version),
        thread_id=task.thread_id,
        idempotency_key="retry-project-attempt-2",
    )
    assert result["duplicate"] is False
    assert len(resume_calls) == 1
    todos = {row.id: row for row in await repository.list_todos(task.id)}
    assert todos["todo-fail"].attempt == 2
    assert todos["todo-fail"].status == "running"

    task = await repository.get_task(task.id)
    duplicate = await agent_tasks.command_agent_task(
        task.id,
        "retry",
        agent_tasks.AgentTaskCommandRequest(expected_version=task.version),
        thread_id=task.thread_id,
        idempotency_key="retry-project-attempt-2",
    )
    assert duplicate["duplicate"] is True
    assert len(resume_calls) == 1
