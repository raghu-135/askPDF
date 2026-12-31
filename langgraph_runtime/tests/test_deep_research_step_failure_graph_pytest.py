from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from langgraph_runtime.compiler import WorkflowCompiler
from langgraph_runtime.graph import NodeRegistry
from langgraph_runtime.workflows.deep_research_nodes import (
    DEEP_NODE_CRITIC,
    DEEP_NODE_PLANNER,
    DEEP_NODE_SYNTHESIZER,
    DEEP_NODE_COORDINATOR,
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
        retry = str(state.get("task_retry_target_node") or "").strip()
        if retry == DEEP_NODE_PLANNER:
            return {"task_controller_route": "replan", "task_todos": list(_COMPLETED_TODO)}
        if retry in {DEEP_NODE_SYNTHESIZER, DEEP_NODE_CRITIC}:
            return {"task_controller_route": "synthesize", "task_todos": list(_COMPLETED_TODO)}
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
        retry = str(state.get("task_retry_target_node") or "").strip()
        if retry == DEEP_NODE_PLANNER:
            return {"task_controller_route": "replan", "task_todos": list(_COMPLETED_TODO)}
        if retry in {DEEP_NODE_SYNTHESIZER, DEEP_NODE_CRITIC}:
            return {"task_controller_route": "synthesize", "task_todos": list(_COMPLETED_TODO)}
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


def _compile_with_stubs(monkeypatch, *, stubs: dict[str, object]):
    registry = NodeRegistry()
    original_get = registry.get
    merged_stubs = {**_default_workflow_stubs(), **stubs}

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
    resumed = await app.ainvoke(Command(resume={"action": "retry"}), config)
    assert calls["target"] >= 2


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
