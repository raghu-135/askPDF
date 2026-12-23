"""Route-target validation for conditional edges through HITL gates."""

from __future__ import annotations

from langgraph_runtime.workflows.graph_validation import GenericGraphValidator


def test_route_target_accepts_immediate_hitl_when_allowed_types_include_hitl_gate():
    """Planner plan-review routes may target the gate without validating downstream arms."""

    validator = GenericGraphValidator()
    adjacency = {
        "task_plan_review_gate": {"deep_task_scheduler", "deep_task_planner"},
        "deep_task_scheduler": set(),
        "deep_task_planner": set(),
    }
    node_types_by_id = {
        "deep_task_planner": "deep_task_planner",
        "task_plan_review_gate": "hitl_gate",
        "deep_task_scheduler": "deep_task_scheduler",
    }
    edges = [
        {
            "from": "deep_task_planner",
            "conditional": True,
            "route_fn": "deep_task_planner_route",
            "routes": {
                "review": "task_plan_review_gate",
                "schedule": "deep_task_scheduler",
            },
        },
    ]
    registry = {
        "deep_task_planner_route": {
            "target_types_by_label": {
                "review": ["hitl_gate"],
                "schedule": ["deep_task_scheduler"],
            },
        },
    }
    errors = validator._collect_route_target_errors(
        edges,
        adjacency,
        node_types_by_id,
        registry,
    )
    assert errors == []


def test_route_target_traverses_hitl_to_validate_downstream_non_hitl_types():
    """Routes that require a downstream worker still walk through an immediate HITL gate."""

    validator = GenericGraphValidator()
    adjacency = {
        "budget_gate": {"deep_task_scheduler"},
        "deep_task_scheduler": set(),
    }
    node_types_by_id = {
        "evidence_critic": "evidence_critic",
        "budget_gate": "hitl_gate",
        "deep_task_scheduler": "deep_task_scheduler",
    }
    edges = [
        {
            "from": "evidence_critic",
            "conditional": True,
            "route_fn": "budget_review",
            "routes": {"continue": "budget_gate"},
        },
    ]
    registry = {
        "budget_review": {
            "target_types_by_label": {
                "continue": ["deep_task_scheduler"],
            },
        },
    }
    errors = validator._collect_route_target_errors(
        edges,
        adjacency,
        node_types_by_id,
        registry,
    )
    assert errors == []


def test_route_target_rejects_downstream_mismatch_behind_hitl_gate():
    validator = GenericGraphValidator()
    adjacency = {
        "budget_gate": {"deep_task_planner"},
        "deep_task_planner": set(),
    }
    node_types_by_id = {
        "budget_gate": "hitl_gate",
        "deep_task_planner": "deep_task_planner",
    }
    edges = [
        {
            "from": "evidence_critic",
            "conditional": True,
            "route_fn": "budget_review",
            "routes": {"continue": "budget_gate"},
        },
    ]
    registry = {
        "budget_review": {
            "target_types_by_label": {
                "continue": ["deep_task_scheduler"],
            },
        },
    }
    errors = validator._collect_route_target_errors(
        edges,
        adjacency,
        node_types_by_id,
        registry,
    )
    assert len(errors) == 1
    assert "deep_task_scheduler" in errors[0]
    assert "deep_task_planner" in errors[0]