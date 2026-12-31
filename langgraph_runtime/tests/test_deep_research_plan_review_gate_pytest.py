from __future__ import annotations

from typing import TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from langgraph_runtime.adapter import _plan_review_resume_channel_update
from langgraph_runtime.router_runtime import _resume_command
from langgraph_runtime.runtime_adapter import RuntimeExecutionContext  # noqa: F401 — adapter channel helper expects this shape
from langgraph_runtime.workflows.deep_research_nodes import deep_task_planner_route
from langgraph_runtime.workflows.state import TASK_TODOS_REPLACE_KEY, merge_task_todos
from runtime_protocol.contracts import RuntimeTaskContext


def test_deep_task_planner_route_skips_review_when_identical_replan_skipped():
    assert deep_task_planner_route({"task_identical_replan_skipped": True}) == "schedule"
    assert deep_task_planner_route({}) == "review"
    assert deep_task_planner_route({"task_identical_replan_skipped": False}) == "review"


def test_deep_task_planner_route_routes_model_failure_to_pause():
    assert deep_task_planner_route({
        "task_step_failure": {"step_kind": "model_step"},
        "task_controller_route": "pause",
    }) == "pause"


def test_resume_command_merges_product_plan_review_channels():
    interrupt = {
        "interrupt_id": "plan-review:1",
        "response_operation": "task.plan_review.respond",
        "decision": {"action": "accept_edited"},
    }
    channel_update = {
        "task_todos": [{"id": "todo-1", "title": "Work", "status": "pending"}],
        "task_plan_revise_guidance": "",
        "task_plan_revision": 2,
    }
    command = _resume_command(interrupt, {}, {}, channel_update=channel_update)
    assert isinstance(command, Command)
    assert command.update["task_todos"] == channel_update["task_todos"]
    assert command.update["task_plan_revision"] == 2
    assert command.update["task_plan_revise_guidance"] == ""


def test_resume_command_ignores_channels_for_non_plan_review_interrupts():
    interrupt = {
        "interrupt_id": "budget:1",
        "response_operation": "task.budget_review.respond",
    }
    command = _resume_command(
        interrupt,
        {},
        {},
        channel_update={"task_todos": [{"id": "todo-1"}]},
    )
    assert command.update is None or "task_todos" not in (command.update or {})


def test_resume_command_reload_revise_guidance_into_checkpoint():
    interrupt = {
        "interrupt_id": "plan-review:rev",
        "response_operation": "task.plan_review.respond",
        "decision": {"action": "revise"},
    }
    channel_update = {
        "task_todos": [{"id": "todo-a", "status": "pending"}],
        "task_plan_revise_guidance": "Focus on web sources",
        "task_plan_revision": 3,
    }
    command = _resume_command(interrupt, {}, {}, channel_update=channel_update)
    assert command.update["task_plan_revise_guidance"] == "Focus on web sources"
    assert command.update["task_plan_revision"] == 3


def test_plan_review_resume_channel_update_reflects_edited_product_todos():
    interrupt = {
        "response_operation": "task.plan_review.respond",
        "decision": {"action": "accept_edited"},
    }
    edited_todo = {
        "id": "todo-1",
        "title": "Edited in product",
        "description": "Changed",
        "status": "pending",
        "profile_id": "document_researcher",
    }
    context = RuntimeExecutionContext(
        task_context=RuntimeTaskContext(
            task_id="task-1",
            objective="Objective",
            todos=(edited_todo,),
            metadata={"plan_revision": 4},
        ),
    )
    update = _plan_review_resume_channel_update(interrupt, context)
    replace_payload = update["task_todos"]
    assert replace_payload[TASK_TODOS_REPLACE_KEY] is True
    assert replace_payload["task_plan_revision"] == 4
    assert merge_task_todos(
        [{"id": "todo-removed", "status": "failed", "plan_revision": 4}],
        replace_payload,
    ) == [{**edited_todo, "plan_revision": 4}]
    assert update["task_plan_revise_guidance"] == ""


@pytest.mark.asyncio
async def test_identical_replan_skip_graph_routes_to_scheduler_not_review_gate():
    class State(TypedDict, total=False):
        task_identical_replan_skipped: bool
        hit: str

    def planner(_state: State) -> State:
        return {"task_identical_replan_skipped": True}

    def scheduler(_state: State) -> State:
        return {"hit": "scheduler"}

    def review_gate(_state: State) -> State:
        interrupt({"type": "plan_review"})
        return {"hit": "review"}

    graph = StateGraph(State)
    graph.add_node("deep_task_planner", planner)
    graph.add_node("deep_task_scheduler", scheduler)
    graph.add_node("task_plan_review_gate", review_gate)
    graph.add_edge(START, "deep_task_planner")
    graph.add_conditional_edges(
        "deep_task_planner",
        deep_task_planner_route,
        {"review": "task_plan_review_gate", "schedule": "deep_task_scheduler"},
    )
    graph.add_edge("deep_task_scheduler", END)
    graph.add_edge("task_plan_review_gate", END)
    compiled = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "plan-review-identical-skip"}}
    result = await compiled.ainvoke({}, config)
    assert result.get("hit") == "scheduler"
