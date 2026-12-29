from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from langgraph_runtime.mcp_client import coerce_tool_arguments
from langgraph_runtime.workflows.deep_research_nodes import (
    _decode_research_plan,
    _normalize_subagent_history_status,
    _planner_invalid_user_message,
    _raise_planner_plan_invalid,
    deep_task_synthesizer,
)
from langgraph_runtime.workflows.state import merge_task_todos
from runtime_protocol.deep_research_todo import non_terminal_todo_ids
from runtime_protocol.errors import RuntimeError as AgentRuntimeError


def test_decode_research_plan_unknown_dependency_user_message():
    raw = json.dumps({
        "objective": "Research",
        "success_criteria": ["Done"],
        "assumptions": [],
        "constraints": [],
        "incorporated_correction_ids": [],
        "todos": [{
            "id": "todo-1",
            "title": "Work",
            "description": "Collect",
            "completion_criteria": "Evidence",
            "dependency_ids": ["todo-2"],
            "priority": 50,
            "required": True,
            "profile_id": "document_researcher",
            "evidence_expectations": [],
            "requires_thread_capture": False,
        }],
    })
    validation = _decode_research_plan(
        raw,
        stage="bounded_replan",
        enabled_profiles=["document_researcher"],
        max_todos=50,
    )
    message = _planner_invalid_user_message(validation)
    assert "invalid plan" in message
    assert "todo-2" in message
    with pytest.raises(AgentRuntimeError) as error:
        _raise_planner_plan_invalid(validation=validation, stage="bounded_replan")
    assert error.value.code == "deep_research_plan_invalid"
    assert "todo-2" in str(error.value.safe_message)


def test_browser_navigate_does_not_map_query_to_url():
    with pytest.raises(ValidationError):
        coerce_tool_arguments("browser_navigate", {"query": "BLEU benchmark site"})


def test_subagent_history_preserves_running_status():
    assert _normalize_subagent_history_status("running") == "running"


def test_merge_task_todos_prefers_running_over_pending():
    merged = merge_task_todos(
        [{"id": "todo-1", "status": "pending", "progress": 0}],
        [{"id": "todo-1", "status": "running", "progress": 0, "attempt": 1}],
    )
    assert merged[0]["status"] == "running"


def test_non_terminal_todo_ids_helper():
    assert non_terminal_todo_ids([
        {"id": "a", "status": "completed"},
        {"id": "b", "status": "running"},
    ]) == ["b"]


@pytest.mark.asyncio
async def test_synthesizer_refuses_while_todos_non_terminal():
    with pytest.raises(AgentRuntimeError, match="in flight"):
        await deep_task_synthesizer(
            {"task_todos": [{"id": "todo-1", "status": "running", "required": True}]},
            {"configurable": {}},
        )