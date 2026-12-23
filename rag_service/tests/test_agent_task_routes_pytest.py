from app.api import agent_tasks
from app.models.deep_research import AgentTaskStatus
from app.services import agent_task_repository as repository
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
    assert "/agent-tasks/{task_id}/plan-review/responses" in post_paths
    assert _resolved_endpoint("/agent-tasks/task-1/course-corrections") == "submit_agent_task_course_correction"
    assert _resolved_endpoint("/agent-tasks/task-1/result-review/responses") == "respond_to_agent_task_result_review"
    assert _resolved_endpoint("/agent-tasks/task-1/budget-review/responses") == "respond_to_agent_task_budget_review"
    assert _resolved_endpoint("/agent-tasks/task-1/plan-review/responses") == "respond_to_agent_task_plan_review"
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
async def test_http_post_turn_completed_returns_202(async_api_client, sample_thread, test_session_maker):
    from tests.test_agent_task_turns_pytest import _completed_task

    task = await _completed_task(
        test_session_maker, sample_thread, key="http-turn-202", user_id="admin"
    )
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/turns",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-turn-202"},
        json={"expected_version": task.version, "instruction": "Add a competitor table."},
    )
    assert response.status_code == 202, response.text
    body = response.json()
    assert body["turn"]["instruction"] == "Add a competitor table."
    assert body.get("linked_run", {}).get("id")


def test_http_post_turn_whitespace_instruction_returns_422(api_client):
    response = api_client.post(
        "/api/agent-tasks/task-1/turns",
        params={"thread_id": "thread-1"},
        headers={"Idempotency-Key": "http-turn-ws"},
        json={"expected_version": 1, "instruction": "   "},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_http_post_turn_canvas_required_returns_400(async_api_client, sample_thread, test_session_maker):
    from tests.test_agent_task_turns_pytest import _completed_task

    task = await _completed_task(
        test_session_maker, sample_thread, key="http-turn-canvas", user_id="admin"
    )
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/turns",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-turn-canvas"},
        json={
            "expected_version": task.version,
            "instruction": "Revise section",
            "section_title": "Intro",
        },
    )
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "task_turn_canvas_required"


@pytest.mark.asyncio
async def test_http_post_turn_review_pending_returns_409(async_api_client, sample_thread, test_session_maker):
    from tests.test_agent_task_turns_pytest import _completed_task

    task = await _completed_task(
        test_session_maker, sample_thread, key="http-turn-review", user_id="admin"
    )
    async with test_session_maker() as session:
        async with session.begin():
            locked = await repository.get_task(task.id)
            locked.status = AgentTaskStatus.AWAITING_APPROVAL.value
            session.add(locked)
    task = await repository.get_task(task.id)
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/turns",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-turn-review"},
        json={"expected_version": task.version, "instruction": "Too soon"},
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "task_turn_review_pending"


@pytest.mark.asyncio
async def test_http_post_turn_capability_unavailable_leaves_task_completed(
    async_api_client, sample_thread, test_session_maker, monkeypatch,
):
    from app.api import agent_tasks
    from runtime_protocol.errors import RuntimeError as AgentRuntimeError
    from tests.test_agent_task_turns_pytest import _completed_task

    async def deny_turn_capability(*_args, **_kwargs):
        raise AgentRuntimeError(
            "runtime_capability_unavailable",
            "Task turn submit is unavailable",
            retryable=False,
        )

    monkeypatch.setattr(agent_tasks, "require_capability", deny_turn_capability)

    task = await _completed_task(
        test_session_maker, sample_thread, key="http-turn-cap-deny", user_id="admin"
    )
    version_before = task.version
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/turns",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-turn-cap-deny"},
        json={"expected_version": task.version, "instruction": "Should not queue."},
    )
    assert response.status_code == 409, response.text
    refreshed = await repository.get_task(task.id)
    assert refreshed is not None
    assert refreshed.status == AgentTaskStatus.COMPLETED.value
    assert refreshed.version == version_before
    assert await repository.list_task_turns(task.id) == []
