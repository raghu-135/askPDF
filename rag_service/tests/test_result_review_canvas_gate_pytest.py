import uuid

import pytest

from app.db.enums import AgentRunStatus
from app.db.jsonb_utils import replace_jsonb_field
from app.models.canvas_artifact import RESEARCH_CANVAS_ARTIFACT_KIND
from app.models.deep_research import AgentTaskStatus
from app.services.agent_task_repository import AgentTaskConflict, respond_to_result_review
from test_agent_task_runtime_projection_pytest import _task_and_run


@pytest.mark.asyncio
async def test_result_review_accept_rejects_missing_canvas(test_session_maker, sample_thread):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    interrupt_id = f"result-review:{run.id}:op"
    async with test_session_maker() as session:
        async with session.begin():
            from app.db.models_sqlmodel import AgentRun, AgentTask

            stored_task = await session.get(AgentTask, task.id)
            stored_run = await session.get(AgentRun, run.id)
            stored_task.status = AgentTaskStatus.AWAITING_APPROVAL.value
            stored_task.active_run_id = run.id
            stored_run.status = AgentRunStatus.AWAITING_HUMAN.value
            replace_jsonb_field(stored_run, "pending_interrupt_json", {
                "status": "pending",
                "interrupt_id": interrupt_id,
                "response_operation": "task.result_review.respond",
                "gaps": ["research_canvas_unpublished: Required research canvas was not published for this run."],
                "warnings": [],
                "provisional_answer": "Summary",
            })

    from app.services import agent_task_repository as repository
    task = await repository.get_task(task.id)
    run = await repository.get_task_run(task.id)

    with pytest.raises(AgentTaskConflict) as conflict:
        await respond_to_result_review(
            task.id,
            run_id=run.id,
            interrupt_id=interrupt_id,
            expected_version=task.version,
            decision="accept",
            followup_input=None,
            idempotency_key="canvas-gate",
        )
    assert conflict.value.code == "result_review_canvas_required"


@pytest.mark.asyncio
async def test_result_review_accept_allows_stale_canvas_gap_when_db_has_canvas(
    test_session_maker,
    sample_thread,
):
    task, run = await _task_and_run(test_session_maker, sample_thread)
    interrupt_id = f"result-review:{run.id}:op"
    canvas_id = str(uuid.uuid4())
    async with test_session_maker() as session:
        async with session.begin():
            from app.db.models_sqlmodel import AgentRun, AgentTask, AgentTaskArtifact

            stored_task = await session.get(AgentTask, task.id)
            stored_run = await session.get(AgentRun, run.id)
            stored_task.status = AgentTaskStatus.AWAITING_APPROVAL.value
            stored_task.active_run_id = run.id
            stored_run.status = AgentRunStatus.AWAITING_HUMAN.value
            session.add(
                AgentTaskArtifact(
                    id=canvas_id,
                    task_id=task.id,
                    agent_run_id=run.id,
                    thread_id=sample_thread.id,
                    ownership_key=f"task:{task.id}:canvas:{canvas_id}",
                    kind=RESEARCH_CANVAS_ARTIFACT_KIND,
                    object_key=f"threads/{sample_thread.id}/artifacts/{canvas_id}",
                    media_type="application/vnd.askpdf.canvas+json",
                    byte_size=10,
                    sha256="abc",
                    validity="valid",
                    summary_json={"title": "Published canvas"},
                )
            )
            replace_jsonb_field(stored_run, "pending_interrupt_json", {
                "status": "pending",
                "interrupt_id": interrupt_id,
                "response_operation": "task.result_review.respond",
                "gaps": ["research_canvas_unpublished: Required research canvas was not published for this run."],
                "warnings": [{"code": "research_canvas_publish_failed", "message": "stale"}],
                "provisional_answer": "Summary",
            })

    from app.services import agent_task_repository as repository

    task = await repository.get_task(task.id)
    run = await repository.get_task_run(task.id)
    updated, duplicate = await respond_to_result_review(
        task.id,
        run_id=run.id,
        interrupt_id=interrupt_id,
        expected_version=task.version,
        decision="accept",
        followup_input=None,
        idempotency_key="canvas-ok",
    )
    assert duplicate is False
    assert updated.status == AgentTaskStatus.COMPLETED.value


@pytest.mark.asyncio
async def test_list_research_canvas_refs_resolves_via_run_when_task_fk_missing(
    test_session_maker,
    sample_thread,
):
    from app.db.models_sqlmodel import AgentTask, AgentTaskArtifact, AgentRun, AgentWorkflow
    from app.services.agent_task_research_canvases import list_research_canvas_refs_for_task_ids

    workflow_id = str(uuid.uuid4())
    task_id = str(uuid.uuid4())
    run_id = str(uuid.uuid4())
    canvas_id = str(uuid.uuid4())
    async with test_session_maker() as session:
        async with session.begin():
            session.add(
                AgentWorkflow(
                    id=workflow_id,
                    name=workflow_id,
                    framework="langgraph",
                    builder_id="langgraph_graph",
                    spec_json={},
                )
            )
            await session.flush()
            session.add(
                AgentTask(
                    id=task_id,
                    thread_id=sample_thread.id,
                    project_id=sample_thread.project_id,
                    workflow_id=workflow_id,
                    objective="Canvas via run",
                    objective_hash=task_id,
                    create_idempotency_key=task_id,
                    status="completed",
                    version=1,
                )
            )
            await session.flush()
            session.add(
                AgentRun(
                    id=run_id,
                    task_id=task_id,
                    thread_id=sample_thread.id,
                    workflow_id=workflow_id,
                    framework="langgraph",
                    builder_id="langgraph_graph",
                    task_attempt=1,
                    status="completed",
                )
            )
            await session.flush()
            session.add(
                AgentTaskArtifact(
                    id=canvas_id,
                    task_id=None,
                    agent_run_id=run_id,
                    thread_id=sample_thread.id,
                    ownership_key=f"run:{run_id}:canvas:{canvas_id}",
                    kind=RESEARCH_CANVAS_ARTIFACT_KIND,
                    object_key=f"threads/{sample_thread.id}/artifacts/{canvas_id}",
                    media_type="application/vnd.askpdf.canvas+json",
                    byte_size=10,
                    sha256="def",
                    validity="valid",
                    summary_json={"title": "Run-linked canvas"},
                )
            )

    refs = await list_research_canvas_refs_for_task_ids(sample_thread.id, [task_id])
    assert len(refs[task_id]) == 1
    assert refs[task_id][0]["id"] == canvas_id