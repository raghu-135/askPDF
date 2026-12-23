from __future__ import annotations

import pytest

from app.agent.tool_registry import NODE_DEEP_RESEARCH_SUBAGENT, validate_tool_call_allowed
from app.models.deep_research import AgentTaskCreateRequest, SubagentProfileId
from app.runtime.hermes_profile import HERMES_BROWSER_TOOL_IDS, resolve_hermes_profile
from app.runtime.langgraph_builder import LangGraphBuilderProvider
from app.services.tool_approval import BROWSER_MCP_TOOL_NAMES, invocation_policies
from app.product_orchestration.builtin_workflows import load_builtin_workflows
from runtime_protocol.contracts import AgentDefinition


@pytest.mark.parametrize("tool_name", sorted(BROWSER_MCP_TOOL_NAMES))
def test_deep_research_subagent_may_call_browser_tools(tool_name: str):
    validate_tool_call_allowed(
        tool_name,
        caller_node=NODE_DEEP_RESEARCH_SUBAGENT,
        caller_node_type=NODE_DEEP_RESEARCH_SUBAGENT,
        caller_capabilities=["task_delegate", "retrieval_web"],
    )


def test_create_request_enables_browser_profile_when_mode_on():
    req = AgentTaskCreateRequest(
        definition_id="deep_research_agent",
        objective="Capture a page",
        llm_model="test/model",
        browser_access_mode="on",
    )
    assert SubagentProfileId.BROWSER in req.enabled_profiles


def test_create_request_rejects_browser_profile_when_mode_off():
    with pytest.raises(ValueError, match="browser_researcher requires browser_access_mode"):
        AgentTaskCreateRequest(
            definition_id="deep_research_agent",
            objective="Capture a page",
            llm_model="test/model",
            browser_access_mode="off",
            enabled_profiles=[
                SubagentProfileId.DOCUMENT,
                SubagentProfileId.BROWSER,
                SubagentProfileId.CRITIC,
            ],
        )


def test_deep_research_builtin_supports_task_browser():
    workflow = next(item for item in load_builtin_workflows() if item["builtin_key"] == "deep_research_agent")
    config = workflow["spec_json"]["config"]
    definition = AgentDefinition(
        "deep_research_agent",
        "langgraph",
        "langgraph_graph",
        definition_metadata={"allowed_tool_ids": config.get("allowed_tool_ids") or []},
    )
    assert LangGraphBuilderProvider().supports_task_browser(definition) is True


def test_invocation_policies_deny_browser_tools_when_mode_off():
    policies = invocation_policies({"browser_access_mode": "off"})
    for tool_name in BROWSER_MCP_TOOL_NAMES:
        assert policies[tool_name]["mode"] == "deny"


def test_invocation_policies_ask_browser_tools_with_task_scope():
    policies = invocation_policies({"browser_access_mode": "ask"}, task_id="task-1")
    for tool_name in BROWSER_MCP_TOOL_NAMES:
        assert policies[tool_name]["mode"] == "ask"
        assert policies[tool_name]["scope"] == "task"


def test_hermes_profile_omits_browser_tools_when_frozen_mode_off():
    profile = resolve_hermes_profile({
        "config": {
            "allowed_tool_ids": list(HERMES_BROWSER_TOOL_IDS) + ["search_knowledge"],
            "browser_access_mode": "off",
            "use_web_search": False,
        },
    })
    assert not set(HERMES_BROWSER_TOOL_IDS) & set(profile["mcp"]["allowed_tool_ids"])


def test_hermes_profile_admits_browser_tools_when_mode_on():
    profile = resolve_hermes_profile({
        "config": {
            "allowed_tool_ids": list(HERMES_BROWSER_TOOL_IDS) + ["search_knowledge"],
            "browser_access_mode": "on",
            "use_web_search": False,
        },
    })
    assert set(HERMES_BROWSER_TOOL_IDS).issubset(set(profile["mcp"]["allowed_tool_ids"]))


def test_hermes_profile_fails_closed_without_browser_mode():
    with pytest.raises(ValueError, match="task_configuration_invalid"):
        resolve_hermes_profile({
            "config": {
                "allowed_tool_ids": ["search_knowledge"],
                "use_web_search": False,
            },
        })