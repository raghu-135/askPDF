from langgraph_runtime.workflows.deep_research_nodes import (
    _build_subagent_tool_input,
    _parse_subagent_action,
    _proposal_work_signature,
    _required_work_signature,
)
import pytest
from pydantic import ValidationError

from runtime_protocol.errors import RuntimeError as AgentRuntimeError

from langgraph_runtime.models.deep_research import (
    DeepResearchPlanProposal,
    DeepResearchSubagentActionDecision,
    DeepResearchTodoProposal,
)


def test_subagent_action_decision_requires_tool_name_when_action_is_tool():
    with pytest.raises(ValidationError):
        DeepResearchSubagentActionDecision(action="tool")


def test_subagent_action_accepts_flat_provider_schema_fields():
    decision = _parse_subagent_action(
        {
            "action": "tool",
            "tool": "inspect_document",
            "document_id": "file-hash-1",
        },
        ("inspect_document", "search_knowledge"),
    )
    assert decision.document_id == "file-hash-1"


def test_subagent_action_rejects_nested_arguments_object():
    from runtime_protocol.model_output_invalid import ModelOutputInvalid

    with pytest.raises(ModelOutputInvalid, match='nested "arguments"'):
        _parse_subagent_action(
            {
                "action": "tool",
                "tool": "inspect_document",
                "arguments": {"document_id": "file-hash-1"},
            },
            ("inspect_document", "search_knowledge"),
        )


def test_browser_navigate_action_parse_and_tool_input_require_full_url():
    decision = _parse_subagent_action(
        {
            "action": "tool",
            "tool": "browser_navigate",
            "url": "https://example.com/report",
        },
        ("browser_navigate",),
    )
    assert decision.url == "https://example.com/report"
    tool_input = _build_subagent_tool_input(decision, "browser_navigate")
    assert tool_input == {"url": "https://example.com/report"}
    with pytest.raises(AgentRuntimeError) as error:
        missing = DeepResearchSubagentActionDecision(action="tool", tool="browser_navigate")
        _build_subagent_tool_input(missing, "browser_navigate")
    assert error.value.code == "browser_invalid_url"


def test_subagent_action_builds_query_for_search_tools():
    decision = _parse_subagent_action(
        {"action": "tool", "tool": "search_knowledge", "query": "transformer layers"},
        ("search_knowledge",),
    )
    tool_input = _build_subagent_tool_input(decision, "search_knowledge")
    assert tool_input["query"] == "transformer layers"


def test_read_context_subagent_rejects_char_budget():
    from runtime_protocol.model_output_invalid import ModelOutputInvalid

    decision = DeepResearchSubagentActionDecision(
        action="tool",
        tool="read_context",
        source_id="src_a",
        char_budget=4000,
    )
    with pytest.raises(ModelOutputInvalid, match="char_budget"):
        _build_subagent_tool_input(decision, "read_context")


def test_subagent_search_tool_requires_query_from_model():
    missing = DeepResearchSubagentActionDecision(action="tool", tool="search_knowledge")
    with pytest.raises(AgentRuntimeError) as error:
        _build_subagent_tool_input(missing, "search_knowledge")
    from runtime_protocol.mcp_tool_errors import SUBAGENT_TOOL_INPUT_INVALID

    assert error.value.code == SUBAGENT_TOOL_INPUT_INVALID


def test_required_work_signature_detects_identical_replan():
    prior = [{
        "profile_id": "document_researcher",
        "title": "Read paper A",
        "description": "Extract methods",
        "dependency_ids": [],
        "status": "failed",
    }]
    proposal = DeepResearchPlanProposal(
        objective="Compare papers",
        success_criteria=["Evidence"],
        assumptions=[],
        constraints=[],
        incorporated_correction_ids=[],
        plan_repair_warnings=[],
        todos=[
            DeepResearchTodoProposal(
                id="todo-1",
                title="Read paper A",
                description="Extract methods",
                completion_criteria="Done",
                dependency_ids=[],
                priority=50,
                required=True,
                evidence_expectations=[],
                requires_thread_capture=False,
                profile_id="document_researcher",
            ),
        ],
    )
    assert _proposal_work_signature(proposal) == _required_work_signature(prior)

