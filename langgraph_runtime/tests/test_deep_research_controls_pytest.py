import json

import pytest

from langgraph_runtime.adapter import _result_from_graph
from langgraph_runtime.models.deep_research import DeepResearchSubagentActionDecision
from langgraph_runtime.mcp_client import coerce_tool_arguments
from langgraph_runtime.workflows.deep_research_nodes import _objective_requests_live_web
from langgraph_runtime.workflows.runtime_invocation import _usage_summary
from langgraph_runtime.models.deep_research import DeepResearchPlanProposal, DeepResearchTodoProposal, SubagentProfileId


def test_subagent_action_schema_has_no_additional_properties_on_arguments():
    schema = DeepResearchSubagentActionDecision.model_json_schema()
    properties = schema.get("properties") or {}
    assert "arguments" not in properties
    assert schema.get("additionalProperties") is False


def test_inspect_document_rejects_non_string_cursor():
    with pytest.raises(Exception):
        coerce_tool_arguments("inspect_document", {"document_id": "doc-1", "cursor": 0})


def test_read_context_rejects_out_of_range_token_budget():
    with pytest.raises(Exception):
        coerce_tool_arguments(
            "read_context",
            {"source_id": "src-1", "token_budget": 0},
        )


def test_usage_summary_includes_provider_reported_cost():
    class _Usage:
        prompt_tokens = 12
        completion_tokens = 8
        total_tokens = 20

    class _Raw:
        response_metadata = {"token_usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20, "cost": 0.0011}}
        usage_metadata = _Usage()

    summary = _usage_summary(_Raw())
    assert summary["total_tokens"] == 20
    assert summary["cost"] == pytest.approx(0.0011)


def test_usage_summary_unwraps_structured_output_raw():
    class _Usage:
        prompt_tokens = 3
        completion_tokens = 7
        total_tokens = 10

    class _Raw:
        usage_metadata = _Usage()

    summary = _usage_summary({"raw": _Raw(), "parsed": {}})
    assert summary["total_tokens"] == 10


def test_cancel_controller_route_projects_cancelled_runtime_status():
    result = _result_from_graph(
        {
            "status": "cancelled",
            "task_controller_route": "cancel",
            "task_cancel_requested": True,
            "task_controller_reason": "user_cancelled",
        },
        operation_id="op-cancel",
    )
    assert result.status == "cancelled"


def test_fail_controller_route_projects_failed_runtime_status():
    result = _result_from_graph(
        {
            "agent_task_id": "task-1",
            "agent_run_id": "run-1",
            "task_version": 1,
            "task_controller_route": "fail",
            "task_controller_reason": "required_work_failed",
            "final_answer": "Deep research could not produce a usable plan.",
            "task_todos": [],
            "task_budget_usage": {},
        },
        operation_id="op-1",
    )
    assert result.status == "failed"
    assert result.orchestration_delta is not None
    assert result.orchestration_delta.result["status"] == "failed"


def test_plan_proposal_rejects_unknown_dependency():
    with pytest.raises(ValueError, match="todo-99"):
        DeepResearchPlanProposal(
            objective="Test",
            success_criteria=["done"],
            assumptions=[],
            constraints=[],
            incorporated_correction_ids=[],
            plan_repair_warnings=[],
            todos=[
                DeepResearchTodoProposal(
                    id="todo-1",
                    title="Read docs",
                    description="d",
                    completion_criteria="c",
                    dependency_ids=["todo-99"],
                    priority=50,
                    required=True,
                    evidence_expectations=[],
                    requires_thread_capture=False,
                    profile_id=SubagentProfileId.DOCUMENT,
                ),
            ],
        )


def test_objective_web_benchmark_detection():
    assert _objective_requests_live_web("Compare to typical US bakery industry benchmarks using web sources")
    assert not _objective_requests_live_web("Summarize the attached PDF only")


def test_correction_prompt_block_includes_result_review_followup():
    from langgraph_runtime.workflows.deep_research_nodes import _correction_prompt_block

    block = _correction_prompt_block({
        "question": "Objective\n\nResult review follow-up: Focus on the PDF only.",
        "task_course_corrections": [],
    })
    assert "result_review_followup" in block
    assert "Focus on the PDF only." in block


def test_correction_prompt_block_includes_task_turn_followup():
    from langgraph_runtime.workflows.deep_research_nodes import _correction_prompt_block

    block = _correction_prompt_block({
        "question": "Objective\n\nTask follow-up turn 2: Expand the competitor table.",
        "task_course_corrections": [],
    })
    assert "task_turn_2" in block
    assert "Expand the competitor table." in block



