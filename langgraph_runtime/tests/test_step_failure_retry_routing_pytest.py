from __future__ import annotations

from typing import Any

import pytest
from langgraph_runtime.workflows import deep_research_nodes
from runtime_protocol.model_output_retry import MODEL_OUTPUT_RETRIES_EXHAUSTED, step_failure_from_model_output_error
from runtime_protocol.errors import RuntimeError as AgentRuntimeError


def test_planner_pause_retry_sets_model_step_target():
    from runtime_protocol.model_output_retry import step_failure_from_model_output_error as pause_from

    exc = AgentRuntimeError(
        MODEL_OUTPUT_RETRIES_EXHAUSTED,
        "invalid",
        details={"model_output_retry": {"attempts": []}},
    )
    pause = pause_from(exc, step_id=deep_research_nodes.DEEP_NODE_PLANNER)
    assert pause["task_step_failure"]["step_kind"] == "model_step"
    assert "todo_id" not in pause["task_step_failure"]


def test_model_step_retry_resume_state_targets_failed_node():
    failure = step_failure_from_model_output_error(
        AgentRuntimeError(MODEL_OUTPUT_RETRIES_EXHAUSTED, "bad plan", details={"model_output_retry": {"attempts": []}}),
        step_id=deep_research_nodes.DEEP_NODE_PLANNER,
    )["task_step_failure"]
    resume_update = {
        "task_step_failure": None,
        "task_step_failure_retry": None,
        "task_model_step_retry": {"step_id": failure["step_id"]},
        "task_retry_target_node": failure["step_id"],
    }
    assert resume_update["task_retry_target_node"] == deep_research_nodes.DEEP_NODE_PLANNER
    assert resume_update["task_model_step_retry"]["step_id"] == deep_research_nodes.DEEP_NODE_PLANNER


@pytest.mark.asyncio
async def test_todo_step_failure_retry_resets_via_scheduler():
    from langgraph_runtime.workflows.deep_research_execution import RuntimeExecutionServices

    state = {
        "task_todos": [
            {"id": "todo-1", "status": "failed", "required": True, "attempt": 2, "max_attempts": 2, "version": 1},
        ],
        "task_step_failure_retry": {"step_kind": "todo", "todo_id": "todo-1"},
    }
    services = RuntimeExecutionServices(
        todos=None,
        artifacts=None,
        budgets=None,
        cancellation=type("C", (), {"requested": lambda self: False})(),
        events=None,
        memory=None,
        state=state,
    )
    meta = services.apply_step_failure_retry()
    assert meta["todo_id"] == "todo-1"
    assert state["task_todos"][0]["status"] == "pending"
    assert state["task_todos"][0]["attempt"] == 1
