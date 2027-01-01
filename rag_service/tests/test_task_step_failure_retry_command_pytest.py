from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException

from app.api import agent_tasks


@pytest.mark.asyncio
async def test_retry_command_records_command_id_for_step_failure_interrupt(monkeypatch):
    task = type(
        "Task",
        (),
        {
            "id": "task-step-fail",
            "version": 4,
            "status": "awaiting_approval",
            "thread_id": "thread-1",
            "workflow_id": "deep_research_agent",
            "objective": "retry test",
            "config_json": {
                "llm_model": "openai/gpt-4.1-mini",
                "context_window": 32768,
                "web_search_mode": "off",
                "browser_access_mode": "off",
            },
        },
    )()
    run = type(
        "Run",
        (),
        {
            "id": "run-step-fail",
            "pending_interrupt_json": {
                "status": "pending",
                "type": "task_step_failure",
                "interrupt_id": "int-1",
                "resume_token": "tok",
                "resume_version": 1,
            },
        },
    )()
    command = type("Command", (), {"id": "cmd-retry-1"})()

    apply_interrupt = AsyncMock(return_value=(task, command, False))
    complete = AsyncMock()
    resume = AsyncMock()

    monkeypatch.setattr(agent_tasks, "_owned_task", AsyncMock(return_value=task))
    monkeypatch.setattr(agent_tasks, "_require_task_capability", AsyncMock())
    monkeypatch.setattr(agent_tasks.repository, "get_task_run", AsyncMock(return_value=run))
    monkeypatch.setattr(agent_tasks.repository, "apply_interrupt_step_retry_command", apply_interrupt)
    monkeypatch.setattr(agent_tasks.repository, "complete_control_command", complete)
    monkeypatch.setattr(agent_tasks.repository, "get_task", AsyncMock(return_value=task))
    monkeypatch.setattr(agent_tasks, "_task_payload", AsyncMock(return_value={"id": task.id, "status": task.status}))
    monkeypatch.setattr(agent_tasks, "AgentRunService", lambda: type("Svc", (), {"resume_agent_run": resume})())

    result = await agent_tasks.command_agent_task(
        task.id,
        "retry",
        agent_tasks.AgentTaskCommandRequest(expected_version=4),
        thread_id="thread-1",
        idempotency_key="retry-step-fail",
    )
    assert result["command_id"] == command.id
    assert result["duplicate"] is False
    apply_interrupt.assert_awaited_once()
    resume.assert_awaited_once()
    complete.assert_awaited_once()


@pytest.mark.asyncio
async def test_retry_command_duplicate_step_failure_skips_resume(monkeypatch):
    task = type(
        "Task",
        (),
        {
            "id": "task-dup",
            "version": 5,
            "status": "awaiting_approval",
            "thread_id": "thread-1",
            "workflow_id": "deep_research_agent",
            "objective": "dup retry",
            "config_json": {
                "llm_model": "openai/gpt-4.1-mini",
                "context_window": 32768,
                "web_search_mode": "off",
                "browser_access_mode": "off",
            },
        },
    )()
    run = type(
        "Run",
        (),
        {
            "id": "run-dup",
            "pending_interrupt_json": {
                "status": "pending",
                "type": "task_step_failure",
                "interrupt_id": "int-dup",
            },
        },
    )()
    command = type("Command", (), {"id": "cmd-dup"})()
    resume = AsyncMock()

    monkeypatch.setattr(agent_tasks, "_owned_task", AsyncMock(return_value=task))
    monkeypatch.setattr(agent_tasks, "_require_task_capability", AsyncMock())
    monkeypatch.setattr(agent_tasks.repository, "get_task_run", AsyncMock(return_value=run))
    monkeypatch.setattr(
        agent_tasks.repository,
        "apply_interrupt_step_retry_command",
        AsyncMock(return_value=(task, command, True)),
    )
    monkeypatch.setattr(agent_tasks, "_task_payload", AsyncMock(return_value={"id": task.id}))
    monkeypatch.setattr(agent_tasks, "AgentRunService", lambda: type("Svc", (), {"resume_agent_run": resume})())

    result = await agent_tasks.command_agent_task(
        task.id,
        "retry",
        agent_tasks.AgentTaskCommandRequest(expected_version=5),
        thread_id="thread-1",
        idempotency_key="retry-dup",
    )
    assert result["command_id"] == command.id
    assert result["duplicate"] is True
    resume.assert_not_awaited()