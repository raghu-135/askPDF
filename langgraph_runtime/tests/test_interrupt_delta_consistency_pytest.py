import pytest

from langgraph_runtime.adapter import _result_from_graph
from runtime_protocol.contracts import validate_runtime_orchestration_consistency


def _plan_review_graph_result() -> dict:
    return {
        "status": "awaiting_human",
        "agent_task_id": "task-plan-1",
        "agent_run_id": "run-plan-1",
        "task_version": 3,
        "task_observed_plan_revision": 1,
        "task_todos": [],
        "task_budget_usage": {},
        "task_incomplete_reasons": ["web search is off for this task."],
        "task_result_warnings": [
            {"code": "research_canvas_unpublished", "message": "Canvas was not published."},
        ],
        "pending_interrupt": {
            "interrupt_id": "plan-int-1",
            "type": "plan_review",
            "status": "pending",
            "response_operation": "task.plan_review.respond",
            "checkpoint_thread_id": "thread-checkpoint-1",
            "title": "Review research plan",
        },
    }


@pytest.mark.parametrize(
    "pending_interrupt",
    [
        _plan_review_graph_result()["pending_interrupt"],
        {
            "interrupt_id": "tool-int-1",
            "type": "tool_approval",
            "status": "pending",
            "response_operation": "run.approval.respond",
            "checkpoint_thread_id": "thread-checkpoint-2",
            "proposed_tool": {"name": "web_search", "arguments": {}},
        },
        {
            "interrupt_id": "budget-int-1",
            "type": "budget_review",
            "status": "pending",
            "response_operation": "task.budget_review.respond",
            "checkpoint_thread_id": "thread-checkpoint-3",
        },
    ],
)
def test_result_from_graph_aligns_interrupt_contract_fields(pending_interrupt):
    payload = {
        **_plan_review_graph_result(),
        "pending_interrupt": pending_interrupt,
    }
    runtime_result = _result_from_graph(
        payload,
        observed_plan_revision=1,
        operation_id="op-plan-review",
        attempt_id="run-plan-1:attempt:1",
        boundary_event_id="pause-plan-review",
    )

    validate_runtime_orchestration_consistency(runtime_result)
    assert runtime_result.interruption == runtime_result.orchestration_delta.pending_interrupt["value"]
    assert runtime_result.output["pending_interrupt"] == runtime_result.interruption
    assert "gaps" in runtime_result.interruption
    assert "warnings" in runtime_result.interruption