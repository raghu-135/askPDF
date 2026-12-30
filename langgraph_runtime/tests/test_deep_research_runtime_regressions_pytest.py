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
from langgraph_runtime.workflows.state import merge_task_todos, task_todos_replace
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
    with pytest.raises(ValidationError):
        coerce_tool_arguments("browser_navigate", {"query": "BLEU benchmark site"})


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
async def test_invoke_tool_for_node_raises_browser_invalid_url(monkeypatch):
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
async def test_subagent_browser_invalid_url_fails_without_second_model_turn(monkeypatch):
    model_calls = 0

    async def fake_call_model(*args, **kwargs):
        nonlocal model_calls
        model_calls += 1
        return ('{"action":"tool","tool":"browser_navigate"}', {})

    def fake_tool_input(decision, tool_name, default_query):
        return {"url": "BLEU benchmark site"}, None

    async def failing_tool(*args, **kwargs):
        raise AgentRuntimeError(
            "browser_invalid_url",
            "URL must include a host.",
            retryable=False,
        )

    monkeypatch.setattr(deep_research_nodes, "_call_model", fake_call_model)
    monkeypatch.setattr(deep_research_nodes, "_subagent_tool_input_or_observation", fake_tool_input)
    monkeypatch.setattr(deep_research_nodes, "invoke_tool_for_node", failing_tool)
    monkeypatch.setattr(deep_research_nodes, "tool_config_for_node", lambda *args, **kwargs: config)
    monkeypatch.setattr(deep_research_nodes, "append_tool_event_for_node", lambda *args, **kwargs: None)

    from langgraph_runtime.workflows.deep_research_execution import CallbackCancellationToken

    class _FakeServices:
        cancellation = CallbackCancellationToken(lambda: False)

        async def consume_budget(self, *args, **kwargs):
            return {}

        def execution_span(self):
            return __import__("contextlib").nullcontext()

    services = _FakeServices()
    state = {
        "question": "Research BLEU",
        "task_plan": {"objective": "Research BLEU", "success_criteria": []},
        "task_limits": {"max_tool_calls_per_subagent": 3},
        "allowed_tool_ids": [],
    }
    config: dict = {"configurable": {"agent_run_id": "run-1"}}
    item = {"todo": {"id": "todo-1", "profile_id": "browser_researcher", "title": "Browse"}}
    with pytest.raises(AgentRuntimeError) as error:
        await deep_research_nodes._invoke_profile_tools_loop(
            state,
            config,
            item,
            services,
            ["browser_navigate"],
            [],
            3,
            [],
            objective="Research BLEU",
            work_item="Browse",
            query="Research BLEU",
            todo=item["todo"],
            tool_call_ids=[],
        )
    assert error.value.code == "browser_invalid_url"
    assert model_calls == 1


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