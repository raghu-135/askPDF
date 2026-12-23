from types import SimpleNamespace

from app.api import agent_tasks
from fastapi import HTTPException
import pytest
from starlette.routing import Match


def _resolved_endpoint(path: str) -> str | None:
    scope = {"type": "http", "method": "POST", "path": path, "root_path": "", "app": None}
    for route in agent_tasks.router.routes:
        match, _ = route.matches(scope)
        if match == Match.FULL:
            return route.endpoint.__name__
    return None


def test_agent_task_post_routes_do_not_shadow_static_actions():
    post_paths = {
        route.path for route in agent_tasks.router.routes
        if "POST" in getattr(route, "methods", set())
    }

    assert "/agent-tasks/{task_id}/commands/{action}" in post_paths
    assert "/agent-tasks/{task_id}/{action}" not in post_paths
    assert "/agent-tasks/{task_id}/course-corrections" in post_paths
    assert "/agent-tasks/{task_id}/result-review/responses" in post_paths
    assert "/agent-tasks/{task_id}/budget-review/responses" in post_paths
    assert _resolved_endpoint("/agent-tasks/task-1/course-corrections") == "submit_agent_task_course_correction"
    assert _resolved_endpoint("/agent-tasks/task-1/result-review/responses") == "respond_to_agent_task_result_review"
    assert _resolved_endpoint("/agent-tasks/task-1/budget-review/responses") == "respond_to_agent_task_budget_review"
    assert _resolved_endpoint("/agent-tasks/task-1/commands/not-an-action") == "command_agent_task"
    assert _resolved_endpoint("/agent-tasks/task-1/not-an-action") is None


@pytest.mark.asyncio
async def test_unknown_lifecycle_action_is_scoped_to_commands_route():
    with pytest.raises(HTTPException) as error:
        await agent_tasks.command_agent_task(
            "task-1",
            "not-an-action",
            agent_tasks.AgentTaskCommandRequest(expected_version=1),
            thread_id="thread-1",
            idempotency_key="unknown-action",
        )

    assert error.value.status_code == 404
    assert error.value.detail == {"code": "task_command_unknown"}


def test_conflict_maps_canvas_required_to_400():
    from app.api.agent_tasks import _conflict
    from app.services.agent_task_repository import AgentTaskConflict

    error = _conflict(AgentTaskConflict("task_turn_canvas_required", "canvas_id is required"))
    assert error.status_code == 400
    assert error.detail["code"] == "task_turn_canvas_required"


def test_turn_create_request_rejects_whitespace_instruction():
    from pydantic import ValidationError

    from app.models.deep_research import AgentTaskTurnCreateRequest

    with pytest.raises(ValidationError):
        AgentTaskTurnCreateRequest(expected_version=1, instruction="   \n\t")


@pytest.mark.asyncio
async def test_submit_agent_task_turn_endpoint_returns_202(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.api import agent_tasks
    from app.models.deep_research import AgentTaskTurnCreateRequest
    from tests.test_agent_task_turns_pytest import _completed_task

    task = await _completed_task(test_session_maker, sample_thread, key="http-turn-ok")
    turn = SimpleNamespace(
        id="turn-http",
        sequence=2,
        instruction="Add a competitor table.",
        linked_run_id=None,
    )
    linked_run = SimpleNamespace(id="run-http-turn", status="created")
    workflow = SimpleNamespace(
        spec_json={"config": {"task_policy": {"orchestration": {}}}},
    )
    monkeypatch.setattr(agent_tasks, "_owned_task", AsyncMock(return_value=task))
    monkeypatch.setattr(agent_tasks.AgentWorkflowRepository, "get_workflow", AsyncMock(return_value=workflow))
    monkeypatch.setattr(agent_tasks, "require_capability", AsyncMock(return_value=None))
    monkeypatch.setattr(agent_tasks, "get_runtime_registry", lambda: None)
    monkeypatch.setattr(
        agent_tasks.repository,
        "submit_task_turn",
        AsyncMock(return_value=(task, turn, False)),
    )
    monkeypatch.setattr(agent_tasks, "ensure_task_run", AsyncMock(return_value=linked_run))
    monkeypatch.setattr(
        agent_tasks.repository,
        "attach_pending_turn_to_run",
        AsyncMock(return_value=turn),
    )
    monkeypatch.setattr(agent_tasks.repository, "get_task", AsyncMock(return_value=task))
    monkeypatch.setattr(agent_tasks, "_task_payload", AsyncMock(return_value={"id": task.id}))
    monkeypatch.setattr(agent_tasks, "_run_payload", lambda run: {"id": run.id})
    response = await agent_tasks.submit_agent_task_turn(
        task.id,
        AgentTaskTurnCreateRequest(expected_version=task.version, instruction="Add a competitor table."),
        thread_id=sample_thread.id,
        idempotency_key="http-turn-1",
    )
    assert response["turn"]["instruction"] == "Add a competitor table."
    assert response["linked_run"]["id"] == "run-http-turn"


def test_http_post_turn_whitespace_instruction_returns_422(api_client):
    response = api_client.post(
        "/api/agent-tasks/task-1/turns",
        params={"thread_id": "thread-1"},
        headers={"Idempotency-Key": "http-turn-ws"},
        json={"expected_version": 1, "instruction": "   "},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_http_post_turn_canvas_required_returns_400(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    from unittest.mock import AsyncMock

    from app.api import agent_tasks
    from app.models.deep_research import AgentTaskTurnCreateRequest
    from app.services.agent_task_repository import AgentTaskConflict
    from fastapi import HTTPException
    from tests.test_agent_task_turns_pytest import _completed_task

    task = await _completed_task(test_session_maker, sample_thread, key="http-turn-canvas")
    workflow = SimpleNamespace(
        spec_json={"config": {"task_policy": {"orchestration": {}}}},
    )
    monkeypatch.setattr(agent_tasks, "_owned_task", AsyncMock(return_value=task))
    monkeypatch.setattr(agent_tasks.AgentWorkflowRepository, "get_workflow", AsyncMock(return_value=workflow))
    monkeypatch.setattr(agent_tasks, "require_capability", AsyncMock(return_value=None))
    monkeypatch.setattr(agent_tasks, "get_runtime_registry", lambda: None)
    monkeypatch.setattr(
        agent_tasks.repository,
        "submit_task_turn",
        AsyncMock(side_effect=AgentTaskConflict("task_turn_canvas_required", "canvas_id is required")),
    )
    with pytest.raises(HTTPException) as error:
        await agent_tasks.submit_agent_task_turn(
            task.id,
            AgentTaskTurnCreateRequest(
                expected_version=task.version,
                instruction="Revise section",
                section_title="Intro",
            ),
            thread_id=sample_thread.id,
            idempotency_key="http-turn-canvas",
        )
    assert error.value.status_code == 400
    assert error.value.detail["code"] == "task_turn_canvas_required"
