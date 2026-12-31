from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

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


@pytest.mark.asyncio
async def test_model_step_retry_routes_back_to_failed_node():
    visits: list[str] = []

    async def planner(_state: dict[str, Any]):
        visits.append("planner")
        if len(visits) == 1:
            return {
                **step_failure_from_model_output_error(
                    AgentRuntimeError(MODEL_OUTPUT_RETRIES_EXHAUSTED, "bad plan", details={"model_output_retry": {"attempts": []}}),
                    step_id="deep_task_planner",
                ),
            }
        return {
            "task_plan": {"objective": "ok"},
            "task_controller_route": None,
            "task_step_failure": None,
        }

    async def review_gate(state: dict[str, Any]):
        failure = state.get("task_step_failure")
        if failure:
            decision = interrupt({"type": "task_step_failure", "step_failure": failure})
            action = str((decision or {}).get("action") if isinstance(decision, dict) else decision or "")
            if action == "retry":
                return {
                    "task_step_failure": None,
                    "task_retry_target_node": "deep_task_planner",
                    "task_model_step_retry": {"step_id": "deep_task_planner"},
                }
        visits.append("review")
        return {}

    class State(dict):
        pass

    graph = StateGraph(State)
    graph.add_node("deep_task_planner", planner)
    graph.add_node("review", review_gate)

    def route_after_planner(state: dict[str, Any]):
        if state.get("task_controller_route") == "pause":
            return "review"
        return "review"

    graph.add_edge(START, "deep_task_planner")
    graph.add_conditional_edges("deep_task_planner", route_after_planner, {"review": "review"})

    def route_after_review(state: dict[str, Any]):
        target = str(state.get("task_retry_target_node") or "").strip()
        if target:
            return target
        return END

    graph.add_conditional_edges("review", route_after_review, {"deep_task_planner": "deep_task_planner", END: END})
    app = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "model-step-retry"}}

    paused = await app.ainvoke({}, config=config)
    assert paused["__interrupt__"]
    resumed = await app.ainvoke(Command(resume={"action": "retry"}), config=config)
    assert visits == ["planner", "review", "planner", "review"]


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