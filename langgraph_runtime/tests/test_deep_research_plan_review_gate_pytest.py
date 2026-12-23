from __future__ import annotations

from langgraph.types import Command

from langgraph_runtime.router_runtime import _resume_command
from langgraph_runtime.workflows.deep_research_nodes import deep_task_planner_route


def test_deep_task_planner_route_skips_review_when_identical_replan_skipped():
    assert deep_task_planner_route({"task_identical_replan_skipped": True}) == "schedule"
    assert deep_task_planner_route({}) == "review"
    assert deep_task_planner_route({"task_identical_replan_skipped": False}) == "review"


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