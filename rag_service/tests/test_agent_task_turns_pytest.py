from __future__ import annotations

import uuid
from unittest.mock import AsyncMock

import pytest

from app.db.enums import AgentRunStatus
from app.db.models_sqlmodel import AgentRun, AgentWorkflow
from app.models.deep_research import AgentTaskStatus
from app.product_orchestration.builtin_workflows import load_builtin_workflows
from app.services import agent_task_repository as repository
from app.services.agent_task_repository import AgentTaskConflict


def _spec() -> dict:
    return next(
        value["spec_json"] for value in load_builtin_workflows()
        if value["builtin_key"] == "deep_research_agent"
    )


def _config() -> dict:
    return {
        "llm_model": "openai/gpt-4.1-mini",
        "context_window": 32768,
        "web_search_mode": "off",
        "browser_access_mode": "off",
        "use_web_search": False,
        "use_browser_access": False,
        "enabled_profiles": [
            "document_researcher",
            "web_researcher",
            "memory_researcher",
        ],
        "limits": {
            "max_todos": 50,
            "max_plan_revisions": 8,
            "max_replans": 5,
            "max_concurrency": 4,
            "max_fanout": 4,
            "max_attempts_per_todo": 2,
            "subagent_timeout_ms": 180_000,
            "max_active_runtime_ms": 3_600_000,
            "max_model_calls": 10_000,
            "max_tool_calls": 100,
            "max_model_tokens": 500_000,
            "max_artifacts": 200,
            "max_artifact_bytes": 104_857_600,
            "max_single_artifact_bytes": 10_485_760,
        },
    }


async def _seed_workflow(test_session_maker) -> None:
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentWorkflow(
                id="deep_research_agent",
                name="Deep Research",
                description="test",
                visibility="builtin",
                is_builtin=True,
                schema_version=1,
                spec_json=_spec(),
                metadata_json={"version": 1},
            ))


async def _completed_task(
    test_session_maker,
    sample_thread,
    *,
    key: str = "turn-task",
    user_id: str | None = None,
):
    await _seed_workflow(test_session_maker)
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=user_id,
        workflow_id="deep_research_agent",
        objective="Research competitors",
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
        status=AgentRunStatus.COMPLETED.value,
        run_metadata_json={"run_kind": "agent_task"},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run)
    await repository.attach_run(task.id, run)
    return await repository.complete_task(task.id, status=AgentTaskStatus.COMPLETED.value, reason="completed")


@pytest.mark.asyncio
async def test_submit_task_turn_reopens_completed_task(test_session_maker, sample_thread):
    task = await _completed_task(test_session_maker, sample_thread)
    model_before = dict(task.config_json or {}).get("llm_model")
    updated, turn, duplicate = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="  Add a comparison table. ",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="turn-1",
    )
    assert duplicate is False
    assert updated.status == AgentTaskStatus.QUEUED.value
    assert updated.current_phase == "task_turn_queued"
    assert turn.sequence == 1
    assert turn.instruction == "Add a comparison table."
    assert dict(updated.config_json or {}).get("llm_model") == model_before


@pytest.mark.asyncio
async def test_submit_task_turn_idempotent(test_session_maker, sample_thread):
    task = await _completed_task(test_session_maker, sample_thread, key="turn-task-idem")
    await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="Expand findings",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="same-key",
    )
    task = await repository.get_task(task.id)
    _, turn2, duplicate = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="Ignored body",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="same-key",
    )
    assert duplicate is True
    turns = await repository.list_task_turns(task.id)
    assert len(turns) == 1
    assert turn2.id == turns[0].id


@pytest.mark.asyncio
async def test_submit_task_turn_rejects_awaiting_approval(test_session_maker, sample_thread):
    task = await _completed_task(test_session_maker, sample_thread, key="turn-task-review")
    async with test_session_maker() as session:
        async with session.begin():
            locked = await repository.get_task(task.id)
            locked.status = AgentTaskStatus.AWAITING_APPROVAL.value
            session.add(locked)
    task = await repository.get_task(task.id)
    with pytest.raises(AgentTaskConflict) as exc:
        await repository.submit_task_turn(
            task.id,
            thread_id=sample_thread.id,
            expected_version=task.version,
            instruction="Too soon",
            canvas_id=None,
            section_title=None,
            excerpt=None,
            idempotency_key="turn-review",
        )
    assert exc.value.code == "task_turn_review_pending"


@pytest.mark.asyncio
async def test_submit_task_turn_rejects_running_task(test_session_maker, sample_thread):
    await _seed_workflow(test_session_maker)
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=None,
        workflow_id="deep_research_agent",
        objective="Active",
        idempotency_key="turn-active",
        config=_config(),
    )
    task, _, _ = await repository.apply_command(
        task.id, action="start", idempotency_key="start", expected_version=task.version,
    )
    with pytest.raises(AgentTaskConflict) as exc:
        await repository.submit_task_turn(
            task.id,
            thread_id=sample_thread.id,
            expected_version=task.version,
            instruction="Nope",
            canvas_id=None,
            section_title=None,
            excerpt=None,
            idempotency_key="turn-active",
        )
    assert exc.value.code == "task_turn_not_completed"


@pytest.mark.asyncio
async def test_submit_task_turn_rejects_cancelled_task(test_session_maker, sample_thread):
    await _seed_workflow(test_session_maker)
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=None,
        workflow_id="deep_research_agent",
        objective="Cancelled task",
        idempotency_key="turn-task-cancelled",
        config=_config(),
    )
    task, _, _ = await repository.apply_command(
        task.id, action="cancel", idempotency_key="cancel", expected_version=task.version,
    )
    task = await repository.get_task(task.id)
    assert task.status == AgentTaskStatus.CANCELLED.value
    with pytest.raises(AgentTaskConflict) as exc:
        await repository.submit_task_turn(
            task.id,
            thread_id=sample_thread.id,
            expected_version=task.version,
            instruction="Nope",
            canvas_id=None,
            section_title=None,
            excerpt=None,
            idempotency_key="turn-cancelled",
        )
    assert exc.value.code == "task_turn_terminal_or_unstarted"


@pytest.mark.asyncio
async def test_submit_task_turn_rejects_invalid_configuration(test_session_maker, sample_thread):
    await _seed_workflow(test_session_maker)
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=None,
        workflow_id="deep_research_agent",
        objective="Broken",
        idempotency_key="turn-invalid-config",
        config={"context_window": 32768},
    )
    task = await repository.complete_task(task.id, status=AgentTaskStatus.COMPLETED.value, reason="completed")
    from fastapi import HTTPException
    from app.services.agent_task_contract import require_valid_task_contract

    with pytest.raises(HTTPException):
        require_valid_task_contract(task)


@pytest.mark.asyncio
async def test_cancel_succeeds_with_invalid_configuration(test_session_maker, sample_thread):
    await _seed_workflow(test_session_maker)
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=None,
        workflow_id="deep_research_agent",
        objective="Cancel me",
        idempotency_key="cancel-invalid",
        config={"context_window": 32768},
    )
    task, _, _ = await repository.apply_command(
        task.id, action="start", idempotency_key="start", expected_version=task.version,
    )
    task, _, _ = await repository.apply_command(
        task.id, action="cancel", idempotency_key="cancel", expected_version=task.version,
    )
    refreshed = await repository.get_task(task.id)
    assert refreshed.status in {AgentTaskStatus.CANCELLING.value, AgentTaskStatus.CANCELLED.value}


@pytest.mark.asyncio
async def test_runtime_question_includes_task_followup_marker(test_session_maker, sample_thread):
    from types import SimpleNamespace

    from app.services.agent_task_runtime import build_task_runtime_question

    task = await _completed_task(test_session_maker, sample_thread, key="turn-runtime-q")
    turn = SimpleNamespace(
        sequence=2,
        instruction="Refresh the executive summary.",
        canvas_id="canvas-review-1",
        section_title="Executive summary",
        excerpt="Old intro",
    )
    question = build_task_runtime_question(objective=task.objective, active_turn=turn)
    assert f"Task follow-up turn {turn.sequence}: Refresh the executive summary." in question
    assert "Executive summary" in question
    assert "Old intro" in question


@pytest.mark.asyncio
async def test_attach_pending_turn_to_run_links_worker_run(test_session_maker, sample_thread):
    task = await _completed_task(test_session_maker, sample_thread, key="turn-worker-link")
    task, turn, _ = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="Worker should link this turn.",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="turn-worker",
    )
    linked_run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json=_spec(),
        status=AgentRunStatus.RUNNING.value,
        run_metadata_json={
            "run_kind": "agent_task",
            "task_turn_id": turn.id,
            "task_turn_sequence": turn.sequence,
        },
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(linked_run)
    await repository.attach_run(task.id, linked_run, parent_run_id=turn.source_run_id)
    attached = await repository.attach_pending_turn_to_run(task.id, linked_run.id)
    assert attached is not None
    assert attached.id == turn.id
    assert attached.linked_run_id == linked_run.id
    assert attached.status == "running"


@pytest.mark.asyncio
async def test_duplicate_submit_retries_unlinked_turn_attach(test_session_maker, sample_thread):
    task = await _completed_task(test_session_maker, sample_thread, key="turn-dup-attach")
    task, turn, duplicate_first = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="Attach on retry.",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="idem-attach",
    )
    assert duplicate_first is False
    assert turn.linked_run_id is None
    linked_run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json=_spec(),
        status=AgentRunStatus.RUNNING.value,
        run_metadata_json={"task_turn_id": turn.id},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(linked_run)
    await repository.attach_run(task.id, linked_run)
    await repository.attach_pending_turn_to_run(task.id, linked_run.id)

    task, turn_dup, duplicate = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="Ignored",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="idem-attach",
    )
    assert duplicate is True
    run_retry = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json=_spec(),
        status=AgentRunStatus.RUNNING.value,
        run_metadata_json={"task_turn_id": turn_dup.id},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run_retry)
    retry = await repository.attach_pending_turn_to_run(task.id, run_retry.id)
    assert retry is not None
    assert retry.linked_run_id == linked_run.id
    assert retry.status == "running"


@pytest.mark.asyncio
async def test_complete_task_failed_closes_open_turn(test_session_maker, sample_thread):
    task = await _completed_task(test_session_maker, sample_thread, key="turn-fail-close")
    task, turn, _ = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="Should close on task failure.",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="turn-fail",
    )
    await repository.complete_task(task.id, status=AgentTaskStatus.FAILED.value, reason="test_failure")
    refreshed = (await repository.list_task_turns(task.id))[0]
    assert refreshed.id == turn.id
    assert refreshed.status == "failed"


@pytest.mark.asyncio
async def test_expire_stale_tasks_closes_open_turn(test_session_maker, sample_thread):
    from app.time_utils import utc_now
    from datetime import timedelta

    task = await _completed_task(test_session_maker, sample_thread, key="turn-expire-close")
    task, turn, _ = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="Should close when task expires.",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="turn-expire",
    )
    async with test_session_maker() as session:
        async with session.begin():
            locked = await session.get(type(task), task.id)
            locked.expires_at = utc_now() - timedelta(minutes=5)
            session.add(locked)
    await repository.expire_stale_tasks(limit=10)
    refreshed = (await repository.list_task_turns(task.id))[0]
    assert refreshed.id == turn.id
    assert refreshed.status == "failed"


@pytest.mark.asyncio
async def test_fail_invalid_runtime_claim_closes_open_turn(test_session_maker, sample_thread):
    await _seed_workflow(test_session_maker)
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=None,
        workflow_id="deep_research_agent",
        objective="Invalid claim",
        idempotency_key="turn-invalid-claim",
        config=_config(),
    )
    from app.db.models_sqlmodel import AgentTaskTurn
    from app.time_utils import utc_now

    now = utc_now()
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentTaskTurn(
                task_id=task.id,
                thread_id=sample_thread.id,
                sequence=1,
                instruction="Open turn",
                idempotency_key="orphan-turn",
                status="queued",
                created_at=now,
                updated_at=now,
            ))
    await repository.fail_invalid_runtime_claim(task.id, code="invalid_runtime_identity")
    turns = await repository.list_task_turns(task.id)
    assert turns[0].status == "failed"


@pytest.mark.asyncio
async def test_get_active_turn_for_run_rejects_previous_linked_turn(test_session_maker, sample_thread):
    task = await _completed_task(test_session_maker, sample_thread, key="turn-stale-active")
    task, turn_one, _ = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="First follow-up.",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="turn-one",
    )
    run_one = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json=_spec(),
        status=AgentRunStatus.RUNNING.value,
        run_metadata_json={"task_turn_id": turn_one.id},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run_one)
    await repository.attach_turn_linked_run(turn_one.id, run_one.id)

    run_two = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json=_spec(),
        status=AgentRunStatus.RUNNING.value,
        run_metadata_json={"result_review_idempotency_key": "retry-1"},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run_two)

    assert await repository.get_active_turn_for_run(task.id, run_two.id) is None
    assert await repository.get_active_turn_for_run(task.id, run_one.id) is not None


@pytest.mark.asyncio
async def test_runtime_attach_pending_turn_helper_links_unlinked_turn(test_session_maker, sample_thread):
    from app.services.agent_task_runtime import _attach_pending_turn_if_needed

    task = await _completed_task(test_session_maker, sample_thread, key="turn-ensure-hook")
    task, turn, _ = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="Runtime hook links me.",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="turn-ensure-hook",
    )
    linked_run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json=_spec(),
        status=AgentRunStatus.RUNNING.value,
        run_metadata_json={"task_turn_id": turn.id},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(linked_run)
    task = await repository.get_task(task.id)
    await _attach_pending_turn_if_needed(task, linked_run)
    refreshed_turn = (await repository.list_task_turns(task.id))[0]
    assert refreshed_turn.linked_run_id == linked_run.id
    assert refreshed_turn.status == "running"


@pytest.mark.asyncio
async def test_rewrite_unsupported_canvas_returns_tool_error(sample_thread, monkeypatch):
    from app.tools.context import ToolInvocationContext
    from app.tools.research_canvas import ResearchCanvasRequest, invoke_research_canvas

    mock_service = AsyncMock()
    mock_service.get = AsyncMock(return_value={
        "id": "canvas-old",
        "status": "unsupported_canvas",
        "spec": None,
        "canvas_error": {"code": "unsupported_canvas"},
    })
    monkeypatch.setattr("app.tools.research_canvas.CanvasService", lambda: mock_service)
    monkeypatch.setattr("app.tools.research_canvas._thread_canvas_format", AsyncMock(return_value="mdx"))
    context = ToolInvocationContext(thread_id=sample_thread.id, run_id=str(uuid.uuid4()))
    result = await invoke_research_canvas(
        ResearchCanvasRequest(operation="rewrite", canvas_id="canvas-old", source="# X"),
        context,
    )
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "unsupported_canvas"


@pytest.mark.asyncio
async def test_recovery_required_closes_open_turns(test_session_maker, sample_thread):
    task = await _completed_task(test_session_maker, sample_thread, key="recovery-turns")
    task, turn, _ = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="Continue research",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="recovery-turn",
    )
    run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        task_id=task.id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json=_spec(),
        status=AgentRunStatus.RUNNING.value,
        run_metadata_json={},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run)
    await repository.attach_turn_linked_run(turn.id, run.id)
    await repository.mark_runtime_projection_recovery_required(
        task.id,
        run.id,
        projection={"delta_event_id": "evt-1"},
        error={"code": "projection_conflict", "message": "failed"},
    )
    turns = await repository.list_task_turns(task.id)
    assert turns[-1].status == "failed"


@pytest.mark.asyncio
async def test_expire_command_closes_open_turns(test_session_maker, sample_thread):
    from app.db.models_sqlmodel import AgentTask
    from sqlmodel import select

    task = await _completed_task(test_session_maker, sample_thread, key="expire-turn-task")
    task, turn, _ = await repository.submit_task_turn(
        task.id,
        thread_id=sample_thread.id,
        expected_version=task.version,
        instruction="One more pass",
        canvas_id=None,
        section_title=None,
        excerpt=None,
        idempotency_key="expire-turn",
    )
    async with test_session_maker() as session:
        async with session.begin():
            row = (await session.execute(select(AgentTask).where(AgentTask.id == task.id).with_for_update())).scalar_one()
            row.status = AgentTaskStatus.PAUSED.value
            row.version += 1
            session.add(row)
    task = await repository.get_task(task.id)
    task, _, _ = await repository.apply_command(
        task.id, action="expire", idempotency_key="expire-cmd", expected_version=task.version,
    )
    turns = await repository.list_task_turns(task.id)
    assert any(item.id == turn.id and item.status == "failed" for item in turns)