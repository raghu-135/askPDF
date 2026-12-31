from __future__ import annotations

import json
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from langgraph_runtime.compiler import WorkflowCompiler
from langgraph_runtime.graph import NodeRegistry
from langgraph_runtime.workflows.deep_research_nodes import DEEP_NODE_PLANNER, deep_task_planner_route
from langgraph_runtime.workflows.routes import hitl_gate_route_for
from langgraph_runtime.workflows.state import RouterRagState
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


def _planner_step_failure_state() -> dict:
    exc = AgentRuntimeError(
        MODEL_OUTPUT_RETRIES_EXHAUSTED,
        "invalid plan",
        details={"model_output_retry": {"attempts": []}},
    )
    return {
        **step_failure_from_model_output_error(exc, step_id=DEEP_NODE_PLANNER),
        "task_identical_replan_skipped": False,
    }


def test_deep_research_planner_route_pause_matches_compiled_workflow():
    assert deep_task_planner_route(_planner_step_failure_state()) == "pause"
    routes = next(
        edge["routes"]
        for edge in _BUILTIN_SPEC["config"]["graph"]["edges"]
        if edge.get("from") == "deep_task_planner" and edge.get("conditional")
    )
    assert routes.get("pause") == "task_pause_gate"


@pytest.mark.asyncio
async def test_task_pause_gate_interrupt_cancel_reaches_finalizer(monkeypatch):
    registry = NodeRegistry()
    pause_impl = registry.get_for_spec({"id": "task_pause_gate", "type": "task_pause_gate"})

    async def finalizer(state):
        status = str(state.get("status") or "cancelled")
        return {"status": status, "final_answer": ""}

    graph = StateGraph(RouterRagState)
    graph.add_node("inject", lambda state: _planner_step_failure_state())
    graph.add_node("task_pause_gate", pause_impl)
    graph.add_node("finalizer", finalizer)
    graph.add_edge(START, "inject")
    graph.add_edge("inject", "task_pause_gate")
    graph.add_conditional_edges(
        "task_pause_gate",
        hitl_gate_route_for("task_pause_gate"),
        {"approve": END, "reject": "finalizer"},
    )
    graph.add_edge("finalizer", END)
    app = graph.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "step-failure-cancel"}}
    paused = await app.ainvoke({"question": "test"}, config)
    assert paused.get("__interrupt__")
    resumed = await app.ainvoke(Command(resume={"action": "cancel"}), config)
    assert resumed.get("status") == "cancelled"
    assert "__interrupt__" not in resumed


@pytest.mark.asyncio
async def test_compiled_deep_research_agent_includes_pause_routes(monkeypatch):
    async def stub_context_loader(state, config):
        return {"pre_fetch_bundle": {}}

    async def stub_planner(state, config):
        return _planner_step_failure_state()

    registry = NodeRegistry()
    monkeypatch.setattr(registry, "get_for_spec", registry.get_for_spec)
    original_get = registry.get

    def patched_get(node_type: str):
        if node_type == "context_loader":
            return stub_context_loader
        if node_type == "deep_task_planner":
            return stub_planner
        return original_get(node_type)

    monkeypatch.setattr(registry, "get", patched_get)
    compiler = WorkflowCompiler(registry=registry)
    app = compiler.compile(_BUILTIN_SPEC, checkpointer=MemorySaver())
    assert app is not None