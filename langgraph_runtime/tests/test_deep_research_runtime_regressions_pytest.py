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
from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.deep_research_nodes import (
    _checkpoint_live_execution_keys,
    _reconcile_orphaned_running_todos,
)
from langgraph_runtime.workflows.state import (
    merge_task_todos,
    task_todos_replace,
)
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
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
    from runtime_protocol.errors import RuntimeError as AgentRuntimeError
    from runtime_protocol.mcp_tool_errors import TOOL_ARGUMENTS_INVALID

    with pytest.raises(AgentRuntimeError) as error:
        coerce_tool_arguments("browser_navigate", {"query": "BLEU benchmark site"})
    assert error.value.code == TOOL_ARGUMENTS_INVALID


def test_subagent_history_preserves_running_status():
    assert _normalize_subagent_history_status("running") == "running"


def test_merge_task_todos_running_to_ready_enables_retry_dispatch():
    merged = merge_task_todos(
        [{"id": "todo-1", "status": "running", "progress": 10, "plan_revision": 1}],
        [{"id": "todo-1", "status": "ready", "progress": 10, "attempt": 1, "plan_revision": 1}],
    )
    assert merged[0]["status"] == "ready"


def test_merge_task_todos_ignores_stale_plan_revision_rows_on_plain_list_merge():
    merged = merge_task_todos(
        [
            {"id": "todo-1", "status": "completed", "plan_revision": 2},
        ],
        [
            {"id": "todo-2", "status": "failed", "plan_revision": 1},
        ],
    )
    assert {row["id"] for row in merged} == {"todo-1"}


def test_merge_task_todos_prefers_running_over_pending():
    merged = merge_task_todos(
        [{"id": "todo-1", "status": "pending", "progress": 0, "plan_revision": 1}],
        [{"id": "todo-1", "status": "running", "progress": 0, "attempt": 1, "plan_revision": 1}],
    )
    assert merged[0]["status"] == "running"


def test_task_todos_replace_user_retry_resets_failed_todo():
    merged = merge_task_todos(
        [
            {
                "id": "todo-1",
                "status": "failed",
                "attempt": 2,
                "error": {"code": "model_output_retries_exhausted"},
                "plan_revision": 1,
            }
        ],
        task_todos_replace(
            1,
            [
                {
                    "id": "todo-1",
                    "status": "pending",
                    "attempt": 3,
                    "manual_step_failure_retry": True,
                    "error": None,
                    "plan_revision": 1,
                }
            ],
        ),
    )
    assert merged[0]["status"] == "pending"
    assert merged[0]["attempt"] == 3
    assert merged[0].get("error") is None


def test_checkpoint_live_execution_keys_includes_running_subagent_history():
    keys = _checkpoint_live_execution_keys(
        {
            "task_work_items": [],
            "task_result_packets": [],
            "task_subagent_history": [
                {
                    "todo_id": "todo-1",
                    "attempt": 1,
                    "status": "running",
                    "execution_key": "ek-live",
                }
            ],
        }
    )
    assert keys == {"ek-live"}


def test_orphan_reconcile_skips_running_todo_with_live_execution_key():
    todos = [{"id": "todo-1", "status": "running", "execution_key": "ek-live"}]
    assert not _reconcile_orphaned_running_todos(todos, active_execution_keys={"ek-live"})
    assert todos[0]["status"] == "running"


def test_orphan_reconcile_fails_running_todo_without_execution_key():
    todos = [{"id": "todo-1", "status": "running", "execution_key": ""}]
    assert _reconcile_orphaned_running_todos(todos, active_execution_keys=set())
    assert todos[0]["status"] == "failed"
    assert todos[0]["result_summary"] == "dispatch_orphaned"


def test_merge_task_todos_replace_resets_failed_todo_on_new_plan_revision():
    merged = merge_task_todos(
        [{"id": "todo-1", "status": "failed", "plan_revision": 1}],
        task_todos_replace(2, [{"id": "todo-1", "status": "pending"}]),
    )
    assert len(merged) == 1
    assert merged[0]["status"] == "pending"
    assert merged[0]["plan_revision"] == 2


def test_merge_task_todos_replace_drops_todos_removed_from_plan():
    merged = merge_task_todos(
        [
            {"id": "todo-1", "status": "completed", "plan_revision": 1},
            {"id": "todo-2", "status": "failed", "plan_revision": 1},
        ],
        task_todos_replace(2, [{"id": "todo-1", "status": "completed"}, {"id": "todo-3", "status": "pending"}]),
    )
    by_id = {row["id"]: row for row in merged}
    assert set(by_id) == {"todo-1", "todo-3"}
    assert by_id["todo-3"]["status"] == "pending"


def test_non_terminal_todo_ids_helper():
    assert non_terminal_todo_ids([
        {"id": "a", "status": "completed"},
        {"id": "b", "status": "running"},
        {"id": "c", "status": "pending"},
        {"id": "d", "status": "ready"},
    ]) == ["b", "c", "d"]


@pytest.mark.asyncio
async def test_invoke_tool_for_node_returns_browser_validation_error(monkeypatch):
    from langgraph_runtime.workflows import runtime_invocation

    class _FailingExecutor:
        async def ainvoke(self, tool_input, config=None):
            raise AgentRuntimeError(
                "browser_invalid_url",
                "URL must include a host.",
                retryable=False,
            )

    monkeypatch.setattr(
        runtime_invocation,
        "resolve_tool_executor",
        lambda tool_name, *, caller_node, config: _FailingExecutor(),
    )
    with pytest.raises(AgentRuntimeError) as error:
        await runtime_invocation.invoke_tool_for_node(
            "browser_navigate",
            {"url": "BLEU benchmark site"},
            state={},
            config={"configurable": {"tool_call_id": "call-browser"}},
            node="deep_subagent",
            started=0.0,
        )
    assert error.value.code == "browser_invalid_url"


@pytest.mark.asyncio
async def test_coordinator_routes_budget_boundary_to_pause(monkeypatch):
    class _Services:
        events = None

        class _Cancellation:
            async def requested(self):
                return False

        cancellation = _Cancellation()

        async def pause_requested(self):
            return False

        async def budget_boundary(self):
            return {"status": "requested", "dimensions": ["model_calls"]}

        async def pending_course_corrections(self):
            return []

        async def budget_snapshot(self):
            return {}

    async def fake_record(_state, _config):
        return [{"id": "todo-1", "status": "running", "required": True}]

    async def fake_context(_state, _config):
        return {}

    monkeypatch.setattr(deep_research_nodes, "services_from_config", lambda _config, _state: _Services())
    monkeypatch.setattr(deep_research_nodes, "_record_result_packets", fake_record)
    monkeypatch.setattr(deep_research_nodes, "assemble_artifact_context", fake_context)
    update = await deep_research_nodes.deep_coordinator(
        {"task_work_items": [], "task_result_packets": [], "question": "Research"},
        {"configurable": {}},
    )
    assert update["task_controller_route"] == "pause"
    assert update["task_controller_reason"] == "budget_boundary"


@pytest.mark.asyncio
async def test_synthesizer_refuses_while_todos_non_terminal():
    with pytest.raises(AgentRuntimeError, match="in flight"):
        await deep_task_synthesizer(
            {"task_todos": [{"id": "todo-1", "status": "running", "required": True}]},
            {"configurable": {}},
        )
