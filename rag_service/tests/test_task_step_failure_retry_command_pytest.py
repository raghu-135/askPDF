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
        pending_interrupt_json={
            "status": "pending",
            "type": "task_step_failure",
            "interrupt_id": "int-retry-test",
            "resume_token": "tok",
            "resume_version": 1,
        },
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
