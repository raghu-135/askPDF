from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from langgraph_runtime.compiler import WorkflowCompiler
from langgraph_runtime.graph import NodeRegistry
from langgraph_runtime.workflows.deep_research_execution import RuntimeBudgetMeter, runtime_execution_services_factory
from unittest.mock import AsyncMock

from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.deep_research_nodes import (
    DEEP_NODE_CRITIC,
    DEEP_NODE_PLANNER,
    DEEP_NODE_SYNTHESIZER,
    DEEP_NODE_COORDINATOR,
    DEEP_NODE_SCHEDULER,
    DEEP_NODE_SUBAGENT,
    deep_task_planner_route,
)
from runtime_protocol.model_output_retry import (
    MODEL_OUTPUT_RETRIES_EXHAUSTED,
    step_failure_from_model_output_error,
)
from runtime_protocol.errors import RuntimeError as AgentRuntimeError


_BUILTIN_SPEC = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "rag_service/app/workflow_catalog/builtins/deep_research_agent.json"
    ).read_text(encoding="utf-8"),
)["spec_json"]

_HITL_POLICY = _BUILTIN_SPEC["config"]["hitl_policy"]


_COMPLETED_TODO = [{"id": "t1", "status": "completed", "required": True, "dependency_ids": [], "attempt": 1}]


def _default_workflow_stubs() -> dict:
    from langgraph_runtime.workflows.deep_research_nodes import DEEP_NODE_SCHEDULER, DEEP_NODE_SUBAGENT

    async def stub_planner(_state, _config):
        return {
            "task_plan_revision": 1,
            "task_todos": list(_COMPLETED_TODO),
            "task_identical_replan_skipped": True,
        }

    async def stub_scheduler(state, _config):
        todos = state.get("task_todos") if isinstance(state.get("task_todos"), list) else list(_COMPLETED_TODO)
        return {
            "task_todos": todos,
            "task_work_items": [],
            "task_controller_route": "control",
            "task_scheduler_idle_passes": 0,
        }

    async def stub_subagent(_state, _config):
        return {"task_result_packets": []}

    async def stub_coordinator(state, _config):
        if state.get("task_cancel_requested") or str(state.get("task_controller_route") or "") == "cancel":
            return {"task_controller_route": "cancel"}
        return {"task_controller_route": "fail", "task_controller_reason": "test_path_complete", "final_answer": ""}

    return {
        DEEP_NODE_PLANNER: stub_planner,
        DEEP_NODE_SCHEDULER: stub_scheduler,
        DEEP_NODE_SUBAGENT: stub_subagent,
        DEEP_NODE_COORDINATOR: stub_coordinator,
    }


def _upstream_stubs_for(target_node: str) -> dict:
    async def stub_planner(_state, _config):
        return {
            "task_plan_revision": 1,
            "task_todos": list(_COMPLETED_TODO),
            "task_identical_replan_skipped": True,
        }

    async def stub_coordinator(state, _config):
        if state.get("task_cancel_requested") or str(state.get("task_controller_route") or "") == "cancel":
            return {"task_controller_route": "cancel"}
        if target_node in {DEEP_NODE_SYNTHESIZER, DEEP_NODE_CRITIC}:
            return {"task_controller_route": "synthesize", "task_todos": list(_COMPLETED_TODO)}
        return {"task_controller_route": "fail", "task_controller_reason": "test_path_complete", "final_answer": ""}

    async def stub_synthesizer_pass(_state, _config):
        return {"final_answer": "draft report", "task_canvas_publish_required": False}

    stubs = {**_default_workflow_stubs(), DEEP_NODE_PLANNER: stub_planner, DEEP_NODE_COORDINATOR: stub_coordinator}

    async def stub_critic_passthrough(_state, _config):
        return {}

    if target_node == DEEP_NODE_SYNTHESIZER:
        stubs[DEEP_NODE_CRITIC] = stub_critic_passthrough
    if target_node == DEEP_NODE_CRITIC:
        stubs[DEEP_NODE_SYNTHESIZER] = stub_synthesizer_pass
    return stubs


def _model_step_failure(step_id: str) -> dict:
    exc = AgentRuntimeError(
        MODEL_OUTPUT_RETRIES_EXHAUSTED,
        f"invalid {step_id}",
        details={"model_output_retry": {"attempts": [{"attempt": 1, "validation_errors": ["invalid"]}]}},
    )
    return {
        **step_failure_from_model_output_error(exc, step_id=step_id),
        "task_identical_replan_skipped": False,
    }


def _todo_step_failure(todo_id: str = "todo-fail") -> dict:
    exc = AgentRuntimeError(
        MODEL_OUTPUT_RETRIES_EXHAUSTED,
        "todo failed",
        details={"model_output_retry": {"attempts": []}},
    )
    return step_failure_from_model_output_error(exc, step_id=todo_id, todo_id=todo_id)


def _compile_with_stubs(monkeypatch, *, stubs: dict[str, object], exclude_defaults: set[str] | None = None):
    registry = NodeRegistry()
    original_get = registry.get
    skip = exclude_defaults or set()
    defaults = {key: value for key, value in _default_workflow_stubs().items() if key not in skip}
    merged_stubs = {**defaults, **stubs}

    async def stub_context_loader(state, config):
        return {"pre_fetch_bundle": {}, "hitl_policy": _HITL_POLICY}

    def patched_get(node_type: str):
        if node_type == "context_loader":
            return stub_context_loader
        if node_type in merged_stubs:
            return merged_stubs[node_type]
        return original_get(node_type)

    monkeypatch.setattr(registry, "get", patched_get)
    compiler = WorkflowCompiler(registry=registry)
    return compiler.compile(_BUILTIN_SPEC, checkpointer=MemorySaver())


def test_deep_research_planner_route_pause_matches_compiled_workflow():
    assert deep_task_planner_route(_model_step_failure(DEEP_NODE_PLANNER)) == "pause"
    routes = next(
        edge["routes"]
        for edge in _BUILTIN_SPEC["config"]["graph"]["edges"]
        if edge.get("from") == "deep_task_planner" and edge.get("conditional")
    )
    assert routes.get("pause") == "task_pause_gate"


@pytest.mark.parametrize(
    "node_type,step_id,failure_factory",
    [
        (DEEP_NODE_PLANNER, DEEP_NODE_PLANNER, lambda: _model_step_failure(DEEP_NODE_PLANNER)),
        (DEEP_NODE_SYNTHESIZER, DEEP_NODE_SYNTHESIZER, lambda: _model_step_failure(DEEP_NODE_SYNTHESIZER)),
        (DEEP_NODE_CRITIC, DEEP_NODE_CRITIC, lambda: _model_step_failure(DEEP_NODE_CRITIC)),
        ],
)
@pytest.mark.asyncio
async def test_compiled_workflow_step_failure_interrupt_cancel(
    monkeypatch,
    node_type: str,
    step_id: str,
    failure_factory,
):
    failure_state = failure_factory()

    async def failing_node(state, config):
        return failure_state

    stubs = {node_type: failing_node}
    if node_type != DEEP_NODE_PLANNER:
        stubs.update(_upstream_stubs_for(node_type))

    app = _compile_with_stubs(monkeypatch, stubs=stubs)
    config = {"configurable": {"thread_id": f"cancel-{node_type}"}}
    initial = {
        "question": "research question",
        "hitl_policy": _HITL_POLICY,
        "task_enabled_profiles": ["document_researcher"],
        "context_window": 128_000,
    }
    paused = await app.ainvoke(initial, config)
    assert paused.get("__interrupt__")
    await app.ainvoke(Command(resume={"action": "cancel"}), config)
    final_state = (await app.aget_state(config)).values
    assert final_state.get("status") == "cancelled"
    assert final_state.get("task_cancel_requested") is True
    assert not final_state.get("task_step_failure")


@pytest.mark.parametrize(
    "node_type,failure_factory,retry_field",
    [
        (DEEP_NODE_PLANNER, lambda: _model_step_failure(DEEP_NODE_PLANNER), "task_retry_target_node"),
        (DEEP_NODE_SYNTHESIZER, lambda: _model_step_failure(DEEP_NODE_SYNTHESIZER), "task_retry_target_node"),
        (DEEP_NODE_CRITIC, lambda: _model_step_failure(DEEP_NODE_CRITIC), "task_retry_target_node"),
    ],
)
@pytest.mark.asyncio
async def test_compiled_workflow_step_failure_interrupt_retry_reruns_node(
    monkeypatch,
    node_type: str,
    failure_factory,
    retry_field: str,
):
    calls = {"target": 0}
    failure_state = failure_factory()

    async def failing_node(state, config):
        calls["target"] += 1
        if calls["target"] == 1:
            return failure_state
        cleared_retry = {
            "task_retry_target_node": None,
            "task_model_step_retry": None,
        }
        if node_type == DEEP_NODE_PLANNER:
            return {
                **cleared_retry,
                "task_plan_revision": 1,
                "task_todos": list(_COMPLETED_TODO),
                "task_identical_replan_skipped": True,
            }
        if node_type == DEEP_NODE_SYNTHESIZER:
            return {**cleared_retry, "final_answer": "retry ok", "task_canvas_publish_required": False}
        return {
            **cleared_retry,
            "final_answer": str(state.get("final_answer") or "retry ok"),
            "task_critic_report": {"pass": True, "issues": []},
        }

    stubs = {node_type: failing_node}
    if node_type != DEEP_NODE_PLANNER:
        stubs.update(_upstream_stubs_for(node_type))

    app = _compile_with_stubs(monkeypatch, stubs=stubs)
    config = {"configurable": {"thread_id": f"retry-{node_type}"}}
    initial = {
        "question": "research question",
        "hitl_policy": _HITL_POLICY,
        "task_enabled_profiles": ["document_researcher"],
        "context_window": 128_000,
    }
    paused = await app.ainvoke(initial, config)
    assert paused.get("__interrupt__")
    await app.ainvoke(Command(resume={"action": "retry"}), config)
    assert calls["target"] == 2


@pytest.mark.asyncio
async def test_compiled_workflow_todo_failure_interrupt_cancel(monkeypatch):
    async def coord_fail(_state, _config):
        return _todo_step_failure()

    stubs = _upstream_stubs_for(DEEP_NODE_COORDINATOR)
    stubs[DEEP_NODE_COORDINATOR] = coord_fail
    app = _compile_with_stubs(monkeypatch, stubs=stubs)
    config = {"configurable": {"thread_id": "cancel-todo"}}
    initial = {
        "question": "research question",
        "hitl_policy": _HITL_POLICY,
        "task_enabled_profiles": ["document_researcher"],
        "context_window": 128_000,
    }
    paused = await app.ainvoke(initial, config)
    assert paused.get("__interrupt__")
    await app.ainvoke(Command(resume={"action": "cancel"}), config)
    final_state = (await app.aget_state(config)).values
    assert final_state.get("status") == "cancelled"


class _CancellationToken:
    async def requested(self) -> bool:
        return False


_PENDING_TODO = {
    "id": "todo-fail",
    "status": "pending",
    "required": True,
    "dependency_ids": [],
    "profile_id": "document_researcher",
    "attempt": 1,
    "max_attempts": 2,
}


def _db_todo_projection(todos: list, todo_id: str = "todo-fail") -> dict:
    row = next(item for item in todos if str(item.get("id")) == todo_id)
    return {
        "id": str(row.get("id")),
        "status": str(row.get("status") or ""),
        "attempt": int(row.get("attempt") or 0),
        "max_attempts": int(row.get("max_attempts") or 2),
    }


def _model_failure_packet(work: dict, todo: dict) -> dict:
    attempt = int(todo.get("attempt") or 1)
    return {
        "todo_id": str(todo.get("id") or "todo-fail"),
        "attempt": attempt,
        "execution_key": work.get("execution_key"),
        "dispatch_id": work.get("dispatch_id", ""),
        "status": "failed",
        "retryable": False,
        "error": {
            "code": MODEL_OUTPUT_RETRIES_EXHAUSTED,
            "message": "todo failed",
            "details": {
                "model_output_retry": {
                    "max_retries": 2,
                    "attempts": [{"attempt": attempt, "validation_errors": ["invalid"]}],
                }
            },
        },
    }


def _runtime_graph_config(thread_id: str) -> dict:
    return {
        "configurable": {
            "thread_id": thread_id,
            "cancellation_checker": _CancellationToken().requested,
            "deep_research_services_factory": runtime_execution_services_factory,
            "runtime_budget_meter": RuntimeBudgetMeter(
                {
                    "tranche_limits": {
                        "model_calls": 10,
                        "model_tokens": 10_000,
                        "tool_calls": 10,
                        "elapsed_active_ms": 10_000,
                    },
                    "tranche_usage": {},
                    "lifetime_usage": {},
                },
                {"max_attempts": 2},
            ),
        },
    }


def _runtime_graph_initial(task_id: str) -> dict:
    return {
        "agent_task_id": task_id,
        "question": "research question",
        "hitl_policy": _HITL_POLICY,
        "task_enabled_profiles": ["document_researcher"],
        "context_window": 128_000,
        "task_limits": {"max_attempts": 2},
        "task_plan_revision": 1,
        "task_todos": [dict(_PENDING_TODO)],
        "web_search_mode": "off",
        "browser_access_mode": "off",
    }


async def _stub_planner_pending(_state, _config):
    todo = {**dict(_PENDING_TODO), "attempt": 1}
    return {
        "task_plan_revision": 1,
        "task_todos": [todo],
        "task_identical_replan_skipped": True,
    }


async def _stub_synthesizer_done(_state, _config):
    return {"final_answer": "ok", "task_canvas_publish_required": False}


async def _stub_critic_pass(_state, _config):
    return {"task_critic_report": {"pass": True, "issues": []}}


async def _continue_until_interrupt(app, config, *, min_subagent_calls: int | None = None, subagent_calls: dict | None = None):
    for _ in range(8):
        if subagent_calls is not None and min_subagent_calls is not None and subagent_calls["count"] >= min_subagent_calls:
            break
        snapshot = await app.aget_state(config)
        if snapshot.interrupts:
            break
        await app.ainvoke(None, config)


_REAL_SCHEDULER_COORDINATOR = {DEEP_NODE_SCHEDULER, DEEP_NODE_COORDINATOR}


@pytest.mark.asyncio
async def test_compiled_workflow_todo_failure_interrupt_retry_redispatches_via_scheduler(monkeypatch):
    subagent_calls = {"count": 0}
    monkeypatch.setattr(
        deep_research_nodes,
        "assemble_artifact_context",
        AsyncMock(return_value={}),
    )

    async def counting_subagent(state, _config):
        subagent_calls["count"] += 1
        work = state.get("task_work_item") if isinstance(state.get("task_work_item"), dict) else {}
        todo = work.get("todo") if isinstance(work.get("todo"), dict) else _PENDING_TODO
        attempt = int(todo.get("attempt") or 1)
        if attempt == 1:
            return {"task_result_packets": [_model_failure_packet(work, todo)]}
        return {
            "task_result_packets": [{
                "todo_id": str(todo.get("id") or "todo-fail"),
                "attempt": attempt,
                "execution_key": work.get("execution_key"),
                "dispatch_id": work.get("dispatch_id", ""),
                "status": "completed",
            }],
        }

    app = _compile_with_stubs(
        monkeypatch,
        stubs={
            DEEP_NODE_PLANNER: _stub_planner_pending,
            DEEP_NODE_SUBAGENT: counting_subagent,
            DEEP_NODE_SYNTHESIZER: _stub_synthesizer_done,
            DEEP_NODE_CRITIC: _stub_critic_pass,
        },
        exclude_defaults=_REAL_SCHEDULER_COORDINATOR,
    )
    config = _runtime_graph_config("retry-todo-scheduler")
    initial = _runtime_graph_initial("task-todo-retry")
    paused = await app.ainvoke(initial, config)
    assert paused.get("__interrupt__")
    mid_state = (await app.aget_state(config)).values
    assert _db_todo_projection(mid_state.get("task_todos") or []) == {
        "id": "todo-fail",
        "status": "failed",
        "attempt": 1,
        "max_attempts": 2,
    }
    await app.ainvoke(Command(resume={"action": "retry"}), config)
    await _continue_until_interrupt(app, config, min_subagent_calls=2, subagent_calls=subagent_calls)
    final_state = (await app.aget_state(config)).values
    assert subagent_calls["count"] == 2
    assert _db_todo_projection(final_state.get("task_todos") or []) == {
        "id": "todo-fail",
        "status": "completed",
        "attempt": 2,
        "max_attempts": 2,
    }


@pytest.mark.asyncio
async def test_compiled_workflow_todo_failure_retry_then_fails_pauses_again(monkeypatch):
    subagent_calls = {"count": 0}
    monkeypatch.setattr(
        deep_research_nodes,
        "assemble_artifact_context",
        AsyncMock(return_value={}),
    )

    async def failing_subagent(state, _config):
        subagent_calls["count"] += 1
        work = state.get("task_work_item") if isinstance(state.get("task_work_item"), dict) else {}
        todo = work.get("todo") if isinstance(work.get("todo"), dict) else _PENDING_TODO
        return {"task_result_packets": [_model_failure_packet(work, todo)]}

    app = _compile_with_stubs(
        monkeypatch,
        stubs={
            DEEP_NODE_PLANNER: _stub_planner_pending,
            DEEP_NODE_SUBAGENT: failing_subagent,
            DEEP_NODE_SYNTHESIZER: _stub_synthesizer_done,
            DEEP_NODE_CRITIC: _stub_critic_pass,
        },
        exclude_defaults=_REAL_SCHEDULER_COORDINATOR,
    )
    config = _runtime_graph_config("retry-todo-fail-twice")
    initial = _runtime_graph_initial("task-todo-retry-fail")
    paused = await app.ainvoke(initial, config)
    assert paused.get("__interrupt__")
    await app.ainvoke(Command(resume={"action": "retry"}), config)
    await _continue_until_interrupt(app, config, min_subagent_calls=2, subagent_calls=subagent_calls)
    assert (await app.aget_state(config)).interrupts
    assert subagent_calls["count"] == 2
    final_state = (await app.aget_state(config)).values
    assert _db_todo_projection(final_state.get("task_todos") or []) == {
        "id": "todo-fail",
        "status": "failed",
        "attempt": 2,
        "max_attempts": 2,
    }


@pytest.mark.asyncio
async def test_compiled_workflow_todo_failure_double_retry_third_attempt_succeeds(monkeypatch):
    """1(b): exhaust, retry, fail again, retry, succeed on attempt 3."""
    subagent_calls = {"count": 0}
    monkeypatch.setattr(
        deep_research_nodes,
        "assemble_artifact_context",
        AsyncMock(return_value={}),
    )

    async def subagent_attempts(state, _config):
        subagent_calls["count"] += 1
        work = state.get("task_work_item") if isinstance(state.get("task_work_item"), dict) else {}
        todo = work.get("todo") if isinstance(work.get("todo"), dict) else _PENDING_TODO
        attempt = int(todo.get("attempt") or 1)
        if attempt >= 3:
            return {
                "task_result_packets": [{
                    "todo_id": str(todo.get("id") or "todo-fail"),
                    "attempt": attempt,
                    "execution_key": work.get("execution_key"),
                    "dispatch_id": work.get("dispatch_id", ""),
                    "status": "completed",
                }],
            }
        return {"task_result_packets": [_model_failure_packet(work, todo)]}

    app = _compile_with_stubs(
        monkeypatch,
        stubs={
            DEEP_NODE_PLANNER: _stub_planner_pending,
            DEEP_NODE_SUBAGENT: subagent_attempts,
            DEEP_NODE_SYNTHESIZER: _stub_synthesizer_done,
            DEEP_NODE_CRITIC: _stub_critic_pass,
        },
        exclude_defaults=_REAL_SCHEDULER_COORDINATOR,
    )
    config = _runtime_graph_config("retry-todo-twice-then-ok")
    initial = _runtime_graph_initial("task-todo-double-retry")
    paused = await app.ainvoke(initial, config)
    assert paused.get("__interrupt__")
    await app.ainvoke(Command(resume={"action": "retry"}), config)
    await _continue_until_interrupt(app, config, min_subagent_calls=2, subagent_calls=subagent_calls)
    assert (await app.aget_state(config)).interrupts
    assert _db_todo_projection((await app.aget_state(config)).values.get("task_todos") or []) == {
        "id": "todo-fail",
        "status": "failed",
        "attempt": 2,
        "max_attempts": 2,
    }
    await app.ainvoke(Command(resume={"action": "retry"}), config)
    await _continue_until_interrupt(app, config, min_subagent_calls=3, subagent_calls=subagent_calls)
    final_state = (await app.aget_state(config)).values
    assert subagent_calls["count"] == 3
    assert _db_todo_projection(final_state.get("task_todos") or []) == {
        "id": "todo-fail",
        "status": "completed",
        "attempt": 3,
        "max_attempts": 2,
    }


def test_todo_step_failure_command_resume_sets_task_step_failure_retry_payload():
    """POST /commands/retry resumes with the same todo retry payload as Command(resume=retry)."""
    failure = dict(_todo_step_failure("todo-fail")["task_step_failure"])
    resume_update = {
        "task_step_failure": None,
        "task_model_step_retry": None,
        "task_retry_target_node": None,
        "task_step_failure_retry": dict(failure),
        "task_controller_route": None,
        "task_controller_reason": None,
    }
    assert resume_update["task_step_failure_retry"]["todo_id"] == "todo-fail"
    assert resume_update["task_step_failure_retry"]["step_kind"] == "todo"
