import pytest

from app.db.enums import AgentRunStatus
from app.db.jsonb_utils import replace_jsonb_field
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