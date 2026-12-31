from __future__ import annotations

import copy
import uuid

import pytest

from app.api import agent_tasks
from app.db.enums import AgentRunStatus
from app.db.jsonb_utils import replace_jsonb_field
from app.db.models_sqlmodel import AgentRun, AgentTask, AgentWorkflow
from app.models.deep_research import (
    AgentTaskStatus,
    DeepResearchPlanProposal,
    DeepResearchTodoProposal,
    SubagentProfileId,
)
from app.product_orchestration.builtin_workflows import load_builtin_workflows
from app.services import agent_task_repository as repository
from app.services.agent_task_repository import AgentTaskConflict
from tests.support.fake_runtime import FakeRuntimeServer, _runtime_capabilities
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


async def _seed_hermes_workflow(test_session_maker) -> None:
    payload = next(item for item in load_builtin_workflows() if item["builtin_key"] == "hermes_rag_agent")
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentWorkflow(
                id="hermes_rag_agent",
                name="Hermes RAG",
                description="test",
                visibility="builtin",
                is_builtin=True,
                schema_version=1,
                spec_json=payload["spec_json"],
                metadata_json={"version": 1},
            ))


async def _hermes_plan_review_task(test_session_maker, sample_thread, *, key: str):
    await _seed_hermes_workflow(test_session_maker)
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id="admin",
        workflow_id="hermes_rag_agent",
        objective="Hermes plan review",
        idempotency_key=key,
        config=_config(),
    )
    spec = next(item for item in load_builtin_workflows() if item["builtin_key"] == "hermes_rag_agent")["spec_json"]
    run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="hermes",
        builder_id="hermes_agent",
        resolved_spec_json=spec,
        status=AgentRunStatus.RUNNING.value,
        run_metadata_json={"run_kind": "agent_task"},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run)
    run = await repository.attach_run(task.id, run)
    return await repository.get_task(task.id), run


async def _set_plan_review_pending(
    test_session_maker,
    task,
    run,
    *,
    interrupt_id: str,
    interrupt_type: str = "plan_review",
):
    async with test_session_maker() as session:
        async with session.begin():
            stored_task = await session.get(AgentTask, task.id)
            stored_run = await session.get(AgentRun, run.id)
            stored_task.status = AgentTaskStatus.AWAITING_APPROVAL.value
            stored_task.current_phase = "plan_review" if interrupt_type == "plan_review" else "budget_review"
            stored_task.active_run_id = run.id
            stored_run.status = AgentRunStatus.AWAITING_HUMAN.value
            replace_jsonb_field(stored_run, "pending_interrupt_json", {
                "interrupt_id": interrupt_id,
                "type": interrupt_type,
                "response_operation": "task.plan_review.respond" if interrupt_type == "plan_review" else "task.budget_review.respond",
                "status": "pending",
                "allowed_actions": ["accept", "accept_edited", "revise"],
                "plan_revision": 1,
            })


@pytest.mark.asyncio
async def test_plan_review_http_accept(async_api_client, test_session_maker, sample_thread):
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="http-plan-accept-task")
    await _set_plan_review_pending(test_session_maker, task, run, interrupt_id="plan-review:http")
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
async def test_plan_review_http_accept_edited(async_api_client, test_session_maker, sample_thread):
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="http-plan-edit-task")
    await _set_plan_review_pending(test_session_maker, task, run, interrupt_id="plan-review:edit")
    task = await repository.get_task(task.id)
    edited = DeepResearchPlanProposal(
        objective="Edited objective",
        success_criteria=["Ship edited plan"],
        assumptions=[],
        constraints=[],
        plan_repair_warnings=[],
        todos=[
            DeepResearchTodoProposal(
                id="todo-edited-1",
                title="Edited step",
                description="Do the edited work",
                completion_criteria="Output is edited",
                priority=1,
                required=True,
                dependency_ids=[],
                evidence_expectations=[],
                requires_thread_capture=False,
                profile_id=SubagentProfileId.DOCUMENT,
            ),
        ],
    )
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/plan-review/responses",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-plan-accept-edited"},
        json={
            "run_id": run.id,
            "interrupt_id": "plan-review:edit",
            "expected_version": task.version,
            "decision": "accept_edited",
            "plan": edited.model_dump(mode="json"),
        },
    )
    assert response.status_code == 200, response.text
    refreshed = await repository.get_task(task.id)
    assert refreshed is not None
    assert refreshed.status == AgentTaskStatus.QUEUED.value
    todos = await repository.list_todos(task.id)
    assert any(todo.id == "todo-edited-1" and todo.title == "Edited step" for todo in todos)


@pytest.mark.asyncio
async def test_plan_review_http_revise(async_api_client, test_session_maker, sample_thread):
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="http-plan-revise-task")
    await _set_plan_review_pending(test_session_maker, task, run, interrupt_id="plan-review:revise")
    task = await repository.get_task(task.id)
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/plan-review/responses",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-plan-revise-ok"},
        json={
            "run_id": run.id,
            "interrupt_id": "plan-review:revise",
            "expected_version": task.version,
            "decision": "revise",
            "guidance": "Add another memory-backed research step",
        },
    )
    assert response.status_code == 200, response.text
    refreshed = await repository.get_task(task.id)
    assert refreshed is not None
    assert refreshed.status == AgentTaskStatus.QUEUED.value
    entries = list((refreshed.config_json or {}).get("plan_revise_context") or [])
    assert entries and "memory-backed" in entries[-1]["guidance"]


@pytest.mark.asyncio
async def test_plan_review_http_capability_denied_hermes(async_api_client, test_session_maker, sample_thread):
    task, run = await _hermes_plan_review_task(test_session_maker, sample_thread, key="http-plan-hermes-cap")
    await _set_plan_review_pending(test_session_maker, task, run, interrupt_id="plan-review:hermes")
    task = await repository.get_task(task.id)
    version_before = task.version
    run = await repository.get_task_run(task.id)
    pending_before = dict(run.pending_interrupt_json or {})
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/plan-review/responses",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-plan-hermes-cap"},
        json={
            "run_id": run.id,
            "interrupt_id": "plan-review:hermes",
            "expected_version": task.version,
            "decision": "accept",
        },
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "runtime_capability_unavailable"
    task_after = await repository.get_task(task.id)
    run_after = await repository.get_task_run(task.id)
    assert task_after is not None and task_after.version == version_before
    assert run_after is not None
    assert dict(run_after.pending_interrupt_json or {}) == pending_before


@pytest.mark.asyncio
async def test_plan_review_http_capability_denied_no_plan_review_interrupt(
    async_api_client, test_session_maker, sample_thread,
):
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="http-plan-cap-noint")
    await _set_plan_review_pending(
        test_session_maker, task, run, interrupt_id="plan-review:wrong-type", interrupt_type="budget_review",
    )
    task = await repository.get_task(task.id)
    version_before = task.version
    stored_run = await repository.get_task_run(task.id)
    pending_before = dict(stored_run.pending_interrupt_json or {})
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/plan-review/responses",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-plan-cap-noint"},
        json={
            "run_id": run.id,
            "interrupt_id": "plan-review:wrong-type",
            "expected_version": task.version,
            "decision": "accept",
        },
    )
    assert response.status_code == 409, response.text
    task_after = await repository.get_task(task.id)
    run_after = await repository.get_task_run(task.id)
    assert task_after.version == version_before
    assert dict(run_after.pending_interrupt_json or {}) == pending_before


@pytest.mark.asyncio
async def test_plan_review_http_capability_denied_resume_disabled(
    async_api_client, test_session_maker, sample_thread, monkeypatch,
):
    from app.runtime.http_adapter import HttpLangGraphRuntimeAdapter

    caps = copy.deepcopy(_runtime_capabilities())
    caps["operations"]["run.resume"] = {
        "support": "conditional",
        "owner": "runtime",
        "enabled": False,
        "disabled_reason": "runtime_capability_unavailable",
    }
    fake_runtime = FakeRuntimeServer(runtime_capabilities=caps)
    fake_adapter = HttpLangGraphRuntimeAdapter(
        base_url="http://fake-langgraph-runtime",
        client=fake_runtime.client(),
    )
    from tests.conftest import _patch_fake_langgraph_runtime

    _patch_fake_langgraph_runtime(monkeypatch, fake_adapter)

    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="http-plan-cap-resume")
    await _set_plan_review_pending(test_session_maker, task, run, interrupt_id="plan-review:resume-off")
    task = await repository.get_task(task.id)
    version_before = task.version
    run_row = await repository.get_task_run(task.id)
    pending_before = dict(run_row.pending_interrupt_json or {})
    response = await async_api_client.post(
        f"/api/agent-tasks/{task.id}/plan-review/responses",
        params={"thread_id": sample_thread.id},
        headers={"Idempotency-Key": "http-plan-cap-resume"},
        json={
            "run_id": run.id,
            "interrupt_id": "plan-review:resume-off",
            "expected_version": task.version,
            "decision": "accept",
        },
    )
    assert response.status_code == 409, response.text
    task_after = await repository.get_task(task.id)
    run_after = await repository.get_task_run(task.id)
    assert task_after.version == version_before
    assert dict(run_after.pending_interrupt_json or {}) == pending_before


@pytest.mark.asyncio
async def test_plan_review_http_guidance_required_returns_400(
    async_api_client, test_session_maker, sample_thread,
):
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="http-plan-revise-empty")
    await _set_plan_review_pending(test_session_maker, task, run, interrupt_id="plan-review:revise")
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
async def test_plan_review_accept_clears_stale_revise_context(test_session_maker, sample_thread):
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="clear-revise-context")
    async with test_session_maker() as session:
        async with session.begin():
            stored = await session.get(AgentTask, task.id)
            config = dict(stored.config_json or {})
            config["plan_revise_context"] = [{
                "guidance": "Old guidance that must not rehydrate",
                "source_run_id": run.id,
                "idempotency_key": "stale",
                "submitted_at": "2020-01-01T00:00:00+00:00",
            }]
            replace_jsonb_field(stored, "config_json", config)
    await _set_plan_review_pending(test_session_maker, task, run, interrupt_id="plan-review:clear")
    task = await repository.get_task(task.id)
    updated, _ = await repository.respond_to_plan_review(
        task.id,
        run_id=run.id,
        interrupt_id="plan-review:clear",
        expected_version=task.version,
        decision="accept",
        plan=None,
        guidance=None,
        idempotency_key="clear-revise",
    )
    assert "plan_revise_context" not in (updated.config_json or {})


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
    task, run = await _plan_review_http_task(test_session_maker, sample_thread, key="completed-todo-task")
    await _set_plan_review_pending(test_session_maker, task, run, interrupt_id="plan-review:completed")
    async with test_session_maker() as session:
        async with session.begin():
            from app.db.models_sqlmodel import AgentTaskTodo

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
        assumptions=[],
        constraints=[],
        plan_repair_warnings=[],
        todos=[
            DeepResearchTodoProposal(
                id="todo-done",
                title="Done",
                description="Completed work",
                completion_criteria="Done when shipped",
                priority=9,
                required=True,
                dependency_ids=[],
                evidence_expectations=[],
                requires_thread_capture=False,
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
        "resume_version": 1,
    })
    assert pending["response_operation"] == "task.plan_review.respond"
    assert pending["allowed_actions"] == ["accept", "accept_edited", "revise"]
