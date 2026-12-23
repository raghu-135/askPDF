"""Built-in LangGraph workflows must pass the same validation path as runtime resolve."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from langgraph_runtime.compiler import WorkflowCompiler
from langgraph_runtime.workflows.graph_validation import GenericGraphValidator
from langgraph_runtime.workflows.node_catalog import get_node_catalog
from langgraph_runtime.workflows.validator import WorkflowValidator
from langgraph_runtime.workflows.tool_permission_validation import collect_tool_permission_errors
from langgraph_runtime.workflows.tool_permission_validation import tool_contracts_by_id

_BUILTIN_DIR = Path(__file__).resolve().parents[2] / "rag_service/app/workflow_catalog/builtins"


def _load_builtin_payload(builtin_key: str) -> dict:
    return json.loads((_BUILTIN_DIR / f"{builtin_key}.json").read_text(encoding="utf-8"))


def _load_spec(builtin_key: str) -> dict:
    return _load_builtin_payload(builtin_key)["spec_json"]


def _langgraph_graph_builtin_keys() -> tuple[str, ...]:
    keys: list[str] = []
    for path in sorted(_BUILTIN_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("framework") == "langgraph" and payload.get("builder_id") == "langgraph_graph":
            keys.append(str(payload["builtin_key"]))
    return tuple(keys)


def test_node_catalog_prefetch_tools_align_with_tool_registry():
    validator = GenericGraphValidator()
    errors = validator._collect_catalog_tool_contract_errors(get_node_catalog(), tool_contracts_by_id())
    assert errors == []


@pytest.mark.parametrize("builtin_key", _langgraph_graph_builtin_keys())
def test_builtin_workflow_validates_and_compiles(builtin_key: str):
    spec = _load_spec(builtin_key)
    WorkflowValidator().validate(spec)
    allowed_tool_ids = set(spec.get("config", {}).get("allowed_tool_ids") or [])
    graph_errors = GenericGraphValidator().collect_errors(spec)
    permission_errors = collect_tool_permission_errors(spec, allowed_tool_ids)
    assert graph_errors == []
    assert permission_errors == []
    WorkflowCompiler().compile(spec, checkpointer=None)


def test_deep_research_agent_has_plan_review_gate_before_scheduler():
    spec = _load_spec("deep_research_agent")
    edges = spec["config"]["graph"]["edges"]
    planner_edge = next(edge for edge in edges if edge.get("from") == "deep_task_planner")
    assert planner_edge.get("conditional") is True
    assert planner_edge.get("route_fn") == "deep_task_planner_route"
    planner_routes = planner_edge.get("routes") or {}
    assert planner_routes.get("review") == "task_plan_review_gate"
    assert planner_routes.get("schedule") == "deep_task_scheduler"
    gate_edge = next(
        edge for edge in edges
        if edge.get("from") == "task_plan_review_gate" and edge.get("route_fn") == "hitl_gate_route"
    )
    routes = gate_edge.get("routes") or {}
    assert routes.get("accept") == "deep_task_scheduler"
    assert routes.get("revise") == "deep_task_planner"


def test_deep_research_agent_admits_document_pdf_page_view():
    allowed = set(_load_spec("deep_research_agent")["config"]["allowed_tool_ids"])
    assert "document_pdf_page_view" in allowed
    role_tools = (
        _load_spec("deep_research_agent")["config"]["task_policy"]["orchestration"]["tool_policy"]["role_tools"]
    )
    assert "view_pdf_page" in role_tools["document_researcher"]