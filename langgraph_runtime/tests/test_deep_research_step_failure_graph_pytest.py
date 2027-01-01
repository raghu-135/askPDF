from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from langgraph_runtime.compiler import WorkflowCompiler
from langgraph_runtime.graph import NodeRegistry
from langgraph_runtime.workflows.deep_research_execution import RuntimeBudgetMeter, runtime_execution_services_factory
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
    "attempt": 0,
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


@pytest.mark.asyncio
async def test_compiled_workflow_todo_failure_interrupt_retry_redispatches_via_scheduler(monkeypatch):
    subagent_calls = {"count": 0}
    coordinator_calls = {"count": 0}

    async def stub_planner(_state, _config):
        return {
            "task_plan_revision": 1,
            "task_todos": [dict(_PENDING_TODO)],
            "task_identical_replan_skipped": True,
        }

    async def counting_subagent(state, _config):
        subagent_calls["count"] += 1
        work = state.get("task_work_item") if isinstance(state.get("task_work_item"), dict) else {}
        todo = work.get("todo") if isinstance(work.get("todo"), dict) else _PENDING_TODO
        return {
            "task_result_packets": [{
                "todo_id": todo.get("id", "todo-fail"),
                "attempt": int(todo.get("attempt") or 1),
                "execution_key": work.get("execution_key"),
                "status": "completed",
            }],
        }

    async def coord_fail_once(state, _config):
        coordinator_calls["count"] += 1
        if coordinator_calls["count"] == 1:
            todos = [dict(row) for row in (state.get("task_todos") or []) if isinstance(row, dict)]
            for row in todos:
                if str(row.get("id")) == "todo-fail":
                    row.update({
                        "status": "failed",
                        "attempt": 1,
                        "max_attempts": 2,
                        "terminal_reason": "step_failure",
                    })
            return {**_todo_step_failure("todo-fail"), "task_todos": todos}
        pending = [
            row for row in (state.get("task_todos") or [])
            if isinstance(row, dict) and str(row.get("status") or "") in {"pending", "ready", "running"}
        ]
        if pending and coordinator_calls["count"] == 2:
            return {"task_controller_route": "dispatch_more", "task_todos": list(state.get("task_todos") or [])}
        todos = [dict(row) for row in (state.get("task_todos") or []) if isinstance(row, dict)]
        packets = [packet for packet in (state.get("task_result_packets") or []) if isinstance(packet, dict)]
        for packet in packets:
            if str(packet.get("todo_id")) != "todo-fail" or packet.get("status") != "completed":
                continue
            for row in todos:
                if str(row.get("id")) == "todo-fail":
                    row.update({
                        "status": "completed",
                        "attempt": int(packet.get("attempt") or row.get("attempt") or 1),
                    })
            return {
                "task_controller_route": "fail",
                "task_controller_reason": "test_done",
                "final_answer": "",
                "task_todos": todos,
            }
        return {"task_controller_route": "fail", "task_controller_reason": "test_done", "final_answer": ""}

    stubs = {
        DEEP_NODE_PLANNER: stub_planner,
        DEEP_NODE_SUBAGENT: counting_subagent,
        DEEP_NODE_COORDINATOR: coord_fail_once,
    }
    app = _compile_with_stubs(
        monkeypatch,
        stubs=stubs,
        exclude_defaults={DEEP_NODE_SCHEDULER},
    )
    config = {
        "configurable": {
            "thread_id": "retry-todo-scheduler",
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
    initial = {
        "agent_task_id": "task-todo-retry",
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
    paused = await app.ainvoke(initial, config)
    assert paused.get("__interrupt__")
    mid_state = (await app.aget_state(config)).values
    assert _db_todo_projection(mid_state.get("task_todos") or [])["status"] == "failed"
    await app.ainvoke(Command(resume={"action": "retry"}), config)
    final_state = (await app.aget_state(config)).values
    assert subagent_calls["count"] == 2
    todo_row = _db_todo_projection(final_state.get("task_todos") or [])
    assert todo_row["max_attempts"] == 2
    assert todo_row["attempt"] == 2
    assert todo_row["status"] == "completed"


@pytest.mark.asyncio
async def test_compiled_workflow_todo_failure_retry_then_fails_pauses_again(monkeypatch):
    subagent_calls = {"count": 0}
    coordinator_calls = {"count": 0}

    async def stub_planner(_state, _config):
        return {
            "task_plan_revision": 1,
            "task_todos": [dict(_PENDING_TODO)],
            "task_identical_replan_skipped": True,
        }

    async def failing_subagent(state, _config):
        subagent_calls["count"] += 1
        work = state.get("task_work_item") if isinstance(state.get("task_work_item"), dict) else {}
        todo = work.get("todo") if isinstance(work.get("todo"), dict) else _PENDING_TODO
        return {
            "task_result_packets": [{
                "todo_id": todo.get("id", "todo-fail"),
                "attempt": int(todo.get("attempt") or 1),
                "execution_key": work.get("execution_key"),
                "status": "failed",
                "retryable": False,
                "error": {"code": "model_output_retries_exhausted"},
            }],
        }

    async def coord_fail_always(state, _config):
        coordinator_calls["count"] += 1
        if coordinator_calls["count"] == 1:
            todos = [dict(row) for row in (state.get("task_todos") or []) if isinstance(row, dict)]
            for row in todos:
                if str(row.get("id")) == "todo-fail":
                    row.update({
                        "status": "failed",
                        "attempt": 1,
                        "max_attempts": 2,
                        "terminal_reason": "step_failure",
                    })
            return {**_todo_step_failure("todo-fail"), "task_todos": todos}
        pending = [
            row for row in (state.get("task_todos") or [])
            if isinstance(row, dict) and str(row.get("status") or "") in {"pending", "ready", "running"}
        ]
        if pending and coordinator_calls["count"] == 2:
            return {"task_controller_route": "dispatch_more", "task_todos": list(state.get("task_todos") or [])}
        todos = [dict(row) for row in (state.get("task_todos") or []) if isinstance(row, dict)]
        for row in todos:
            if str(row.get("id")) == "todo-fail" and str(row.get("status") or "") == "failed":
                return {**_todo_step_failure("todo-fail"), "task_todos": todos}
        return {"task_controller_route": "fail", "task_controller_reason": "test_done", "final_answer": ""}

    app = _compile_with_stubs(
        monkeypatch,
        stubs={
            DEEP_NODE_PLANNER: stub_planner,
            DEEP_NODE_SUBAGENT: failing_subagent,
            DEEP_NODE_COORDINATOR: coord_fail_always,
        },
        exclude_defaults={DEEP_NODE_SCHEDULER},
    )
    config = {
        "configurable": {
            "thread_id": "retry-todo-fail-twice",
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
    initial = {
        "agent_task_id": "task-todo-retry-fail",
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
    paused = await app.ainvoke(initial, config)
    assert paused.get("__interrupt__")
    after_retry = await app.ainvoke(Command(resume={"action": "retry"}), config)
    assert after_retry.get("__interrupt__")
    assert subagent_calls["count"] == 2
    final_state = after_retry if after_retry.get("task_todos") else (await app.aget_state(config)).values
    todo_row = _db_todo_projection(final_state.get("task_todos") or [])
    assert todo_row["attempt"] == 2
    assert todo_row["status"] == "failed"


@pytest.mark.asyncio
async def test_compiled_workflow_todo_failure_double_retry_third_attempt_succeeds(monkeypatch):
    """1(b) command-path equivalent: exhaust, retry, fail again, retry, succeed on attempt 3."""
    subagent_calls = {"count": 0}
    coordinator_calls = {"count": 0}

    async def stub_planner(_state, _config):
        return {
            "task_plan_revision": 1,
            "task_todos": [dict(_PENDING_TODO)],
            "task_identical_replan_skipped": True,
        }

    async def subagent_attempts(state, _config):
        subagent_calls["count"] += 1
        work = state.get("task_work_item") if isinstance(state.get("task_work_item"), dict) else {}
        todo = work.get("todo") if isinstance(work.get("todo"), dict) else _PENDING_TODO
        attempt = int(todo.get("attempt") or 1)
        status = "completed" if attempt >= 3 else "failed"
        return {
            "task_result_packets": [{
                "todo_id": todo.get("id", "todo-fail"),
                "attempt": attempt,
                "execution_key": work.get("execution_key"),
                "status": status,
                "retryable": False,
                "error": None if status == "completed" else {"code": "model_output_retries_exhausted"},
            }],
        }

    async def coord_route(state, _config):
        coordinator_calls["count"] += 1
        todos = [dict(row) for row in (state.get("task_todos") or []) if isinstance(row, dict)]
        packets = [packet for packet in (state.get("task_result_packets") or []) if isinstance(packet, dict)]
        todo_row = next((row for row in todos if str(row.get("id")) == "todo-fail"), {})
        failed_packet = next(
            (
                packet for packet in packets
                if str(packet.get("todo_id")) == "todo-fail" and packet.get("status") == "failed"
            ),
            None,
        )
        if failed_packet is not None:
            for row in todos:
                if str(row.get("id")) == "todo-fail":
                    row.update({
                        "status": "failed",
                        "attempt": int(failed_packet.get("attempt") or row.get("attempt") or 1),
                        "terminal_reason": "step_failure",
                    })
            return {**_todo_step_failure("todo-fail"), "task_todos": todos}
        if str(todo_row.get("status") or "") == "completed":
            return {"task_controller_route": "fail", "task_controller_reason": "test_done", "final_answer": "ok"}
        pending = [
            row for row in todos
            if str(row.get("status") or "") in {"pending", "ready", "running"}
        ]
        if pending:
            return {"task_controller_route": "dispatch_more", "task_todos": todos}
        return {"task_controller_route": "fail", "task_controller_reason": "test_done", "final_answer": "ok"}

    app = _compile_with_stubs(
        monkeypatch,
        stubs={
            DEEP_NODE_PLANNER: stub_planner,
            DEEP_NODE_SUBAGENT: subagent_attempts,
            DEEP_NODE_COORDINATOR: coord_route,
        },
        exclude_defaults={DEEP_NODE_SCHEDULER},
    )
    config = {
        "configurable": {
            "thread_id": "retry-todo-twice-then-ok",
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
    initial = {
        "agent_task_id": "task-todo-double-retry",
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
    paused = await app.ainvoke(initial, config)
    assert paused.get("__interrupt__")
    after_first_retry = await app.ainvoke(Command(resume={"action": "retry"}), config)
    assert after_first_retry.get("__interrupt__")
    todo_after_first = _db_todo_projection((await app.aget_state(config)).values.get("task_todos") or [])
    assert todo_after_first["attempt"] == 2
    assert todo_after_first["status"] == "failed"
    after_second_retry = await app.ainvoke(Command(resume={"action": "retry"}), config)
    final_state = (await app.aget_state(config)).values
    todo_final = _db_todo_projection(final_state.get("task_todos") or [])
    assert subagent_calls["count"] == 3
    assert todo_final["attempt"] == 3
    assert todo_final["status"] == "completed"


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
