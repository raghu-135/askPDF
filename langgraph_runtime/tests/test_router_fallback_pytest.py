from langgraph_runtime.workflows.enums import PlannerRoute
from langgraph_runtime.workflows.planning import execution_plan_contract_errors


def test_execution_plan_contract_rejects_object_shaped_steps():
    errors = execution_plan_contract_errors(
        {"route": "execute", "execution_plan": [{"node": "retrieval_worker"}]},
        use_web_search=False,
        worker_nodes=[{"id": "retrieval_worker", "type": "retrieval_worker"}],
    )
    assert any("worker node id strings" in error for error in errors)


def test_execution_plan_contract_rejects_legacy_steps_alias():
    errors = execution_plan_contract_errors(
        {"route": PlannerRoute.EXECUTE.value, "steps": ["retrieval_worker"]},
        use_web_search=False,
        use_browser_access=False,
    )
    assert any("legacy steps" in error for error in errors)


def test_execution_plan_contract_rejects_invalid_route():
    errors = execution_plan_contract_errors(
        {"route": "bogus", "execution_plan": ["retrieval_worker"]},
        use_web_search=False,
        use_browser_access=False,
    )
    assert any("route must be one of" in error for error in errors)


def test_execution_plan_contract_rejects_whitespace_and_duplicate_worker_ids():
    errors = execution_plan_contract_errors(
        {"route": PlannerRoute.EXECUTE.value, "execution_plan": [" retrieval_worker", "retrieval_worker"]},
        use_web_search=False,
        worker_nodes=[{"id": "retrieval_worker", "type": "retrieval_worker"}],
    )
    assert any("whitespace" in error for error in errors)
    dup_errors = execution_plan_contract_errors(
        {
            "route": PlannerRoute.EXECUTE.value,
            "execution_plan": ["retrieval_worker", "retrieval_worker"],
        },
        use_web_search=False,
        worker_nodes=[{"id": "retrieval_worker", "type": "retrieval_worker"}],
    )
    assert any("duplicate" in error for error in dup_errors)


def test_execution_plan_contract_rejects_non_list_worker_decisions():
    errors = execution_plan_contract_errors(
        {"route": PlannerRoute.EXECUTE.value, "worker_decisions": {"bad": True}},
        use_web_search=False,
        worker_nodes=[],
    )
    assert any("worker_decisions must be an array" in error for error in errors)


def test_execution_plan_contract_requires_non_empty_execute_plan():
    errors = execution_plan_contract_errors(
        {"route": PlannerRoute.EXECUTE.value, "execution_plan": []},
        use_web_search=False,
        use_browser_access=False,
    )
    assert any("non-empty execution_plan" in error for error in errors)
