from __future__ import annotations

import uuid

import pytest

from app.api import agent_tasks
from app.db.enums import AgentRunStatus
from app.db.jsonb_utils import replace_jsonb_field
from app.db.models_sqlmodel import AgentRun
from app.models.deep_research import AgentTaskStatus
from app.services import agent_task_repository as repository
from app.services.agent_task_repository import AgentTaskConflict
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from tests.test_agent_task_turns_pytest import _completed_task, _config, _seed_workflow, _spec


def test_conflict_maps_plan_review_validation_errors_to_400():
    for code in (
        "plan_review_plan_required",
        "plan_review_guidance_required",
        "plan_review_decision_invalid",
        "plan_invalid",
    ):
        error = agent_tasks._conflict(AgentTaskConflict(code, "msg"))
        assert error.status_code == 400
        assert error.detail["code"] == code


async def _plan_review_http_task(test_session_maker, sample_thread, *, key: str):
    await _seed_workflow(test_session_maker)
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id="admin",
        workflow_id="deep_research_agent",
        objective="Plan review HTTP",
        idempotency_key=key,
        config=_config(),
    )
    run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json=_spec(),
        status=AgentRunStatus.RUNNING.value,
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
async def test_plan_review_http_accept(async_api_client, test_session_maker, sample_thread, monkeypatch):
    async def allow_capability(*_args, **_kwargs):
        return None

    monkeypatch.setattr(agent_tasks, "require_capability", allow_capability)
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="http-plan-accept-task")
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
                "interrupt_id": "plan-review:http",
                "type": "plan_review",
                "response_operation": "task.plan_review.respond",
                "status": "pending",
                "allowed_actions": ["accept", "accept_edited", "revise"],
                "plan_revision": 1,
            })

    task = await repository.get_task(task.id)
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/plan-review/responses",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-plan-accept"},
        json={
            "run_id": run.id,
            "interrupt_id": "plan-review:http",
            "expected_version": task.version,
            "decision": "accept",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task"]["status"] == AgentTaskStatus.QUEUED.value
    assert body["duplicate"] is False


@pytest.mark.asyncio
async def test_plan_review_http_capability_denied_returns_409(
    async_api_client, test_session_maker, sample_thread, monkeypatch,
):
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="http-plan-cap-task")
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
                "interrupt_id": "plan-review:cap",
                "type": "plan_review",
                "response_operation": "task.plan_review.respond",
                "status": "pending",
            })

    task = await repository.get_task(task.id)

    async def deny(*_args, **_kwargs):
        raise AgentRuntimeError(
            "runtime_capability_unavailable",
            "Plan review is disabled",
            retryable=False,
        )

    monkeypatch.setattr(agent_tasks, "require_capability", deny)
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/plan-review/responses",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-plan-cap"},
        json={
            "run_id": run.id,
            "interrupt_id": "plan-review:cap",
            "expected_version": task.version,
            "decision": "accept",
        },
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "runtime_capability_unavailable"


@pytest.mark.asyncio
async def test_plan_review_http_guidance_required_returns_400(
    async_api_client, test_session_maker, sample_thread,
):
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="http-plan-revise-task")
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
                "interrupt_id": "plan-review:revise",
                "type": "plan_review",
                "response_operation": "task.plan_review.respond",
                "status": "pending",
            })

    task = await repository.get_task(task.id)
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/plan-review/responses",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-plan-revise"},
        json={
            "run_id": run.id,
            "interrupt_id": "plan-review:revise",
            "expected_version": task.version,
            "decision": "revise",
        },
    )
    assert response.status_code == 422, response.text


@pytest.mark.asyncio
async def test_http_post_turn_plan_review_pending_returns_409(async_api_client, sample_thread, test_session_maker):
    task = await _completed_task(
        test_session_maker, sample_thread, key="http-plan-turn", user_id="admin",
    )
    async with test_session_maker() as session:
        async with session.begin():
            from app.db.models_sqlmodel import AgentTask

            locked = await session.get(AgentTask, task.id)
            locked.status = AgentTaskStatus.AWAITING_APPROVAL.value
            locked.current_phase = "plan_review"
            session.add(locked)
    task = await repository.get_task(task.id)
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/turns",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-plan-turn"},
        json={"expected_version": task.version, "instruction": "Too soon"},
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "task_turn_review_pending"
    assert "Plan review" in response.json()["detail"]["message"]


@pytest.mark.asyncio
async def test_plan_review_completed_todo_priority_change_rejected(test_session_maker, sample_thread):
    from app.models.deep_research import DeepResearchPlanProposal, DeepResearchTodoProposal, SubagentProfileId

    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="completed-todo-task")
    async with test_session_maker() as session:
        async with session.begin():
            from app.db.models_sqlmodel import AgentRun, AgentTask, AgentTaskTodo

            stored_task = await session.get(AgentTask, task.id)
            stored_run = await session.get(AgentRun, run.id)
            stored_task.status = AgentTaskStatus.AWAITING_APPROVAL.value
            stored_task.current_phase = "plan_review"
            stored_task.active_run_id = run.id
            stored_run.status = AgentRunStatus.AWAITING_HUMAN.value
            replace_jsonb_field(stored_run, "pending_interrupt_json", {
                "interrupt_id": "plan-review:completed",
                "type": "plan_review",
                "response_operation": "task.plan_review.respond",
                "status": "pending",
                "plan_revision": 1,
            })
            session.add(AgentTaskTodo(
                id="todo-done",
                task_id=task.id,
                title="Done",
                description="Completed work",
                completion_criteria="Done when shipped",
                priority=1,
                required=True,
                dependency_ids_json=[],
                profile_id="document_researcher",
                status="completed",
            ))

    task = await repository.get_task(task.id)
    plan = DeepResearchPlanProposal(
        objective="Obj",
        success_criteria=["ok"],
        todos=[
                DeepResearchTodoProposal(
                    id="todo-done",
                    title="Done",
                    description="Completed work",
                    completion_criteria="Done when shipped",
                    priority=9,
                required=True,
                dependency_ids=[],
                profile_id=SubagentProfileId.DOCUMENT,
            ),
        ],
    )
    with pytest.raises(AgentTaskConflict) as conflict:
        await repository.respond_to_plan_review(
            task.id,
            run_id=run.id,
            interrupt_id="plan-review:completed",
            expected_version=task.version,
            decision="accept_edited",
            plan=plan,
            guidance=None,
            idempotency_key="completed-edit",
        )
    assert conflict.value.code == "plan_completed_todo_changed"


@pytest.mark.asyncio
async def test_normalize_plan_review_pending_without_orchestration_delta(test_session_maker, sample_thread):
    task, _run = await _plan_review_http_task(test_session_maker, sample_thread, key="normalize-plan-task")
    pending = await repository.normalize_plan_review_pending_interrupt(task.id, {
        "type": "plan_review",
        "response_operation": "run.resume",
        "status": "pending",
    })
    assert pending["response_operation"] == "task.plan_review.respond"
    assert pending["allowed_actions"] == ["accept", "accept_edited", "revise"]