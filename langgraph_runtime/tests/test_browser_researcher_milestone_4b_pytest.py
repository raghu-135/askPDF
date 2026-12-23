from __future__ import annotations

import pytest

from langgraph_runtime.agent.tool_registry import NODE_DEEP_RESEARCH_SUBAGENT, validate_tool_call_allowed
from langgraph_runtime.models.deep_research import AgentTaskCreateRequest, SubagentProfileId
from langgraph_runtime.workflows.deep_research_nodes import BROWSER_MCP_TOOL_NAMES, _permitted_profile_tools


@pytest.mark.parametrize("tool_name", sorted(BROWSER_MCP_TOOL_NAMES))
def test_node_catalog_allows_browser_tools_for_subagent(tool_name: str):
    validate_tool_call_allowed(
        tool_name,
        caller_node=NODE_DEEP_RESEARCH_SUBAGENT,
        caller_node_type=NODE_DEEP_RESEARCH_SUBAGENT,
        caller_capabilities=["task_delegate", "retrieval_web"],
    )


def test_permitted_profile_tools_for_browser_researcher():
    state = {
        "browser_access_mode": "on",
        "allowed_tool_ids": [
            "browser_navigate",
            "browser_snapshot",
            "browser_act",
            "browser_read",
            "browser_save_to_thread",
        ],
        "task_orchestration": {
            "tool_policy": {
                "role_tools": {
                    "browser_researcher": list(BROWSER_MCP_TOOL_NAMES),
                },
            },
        },
    }
    permitted = _permitted_profile_tools(state, "browser_researcher")
    assert set(permitted) == set(BROWSER_MCP_TOOL_NAMES)


def test_permitted_profile_tools_empty_when_browser_mode_off():
    state = {
        "browser_access_mode": "off",
        "allowed_tool_ids": ["browser_navigate"],
        "task_orchestration": {
            "tool_policy": {
                "role_tools": {"browser_researcher": list(BROWSER_MCP_TOOL_NAMES)},
            },
        },
    }
    assert _permitted_profile_tools(state, "browser_researcher") == ()


def test_langgraph_create_request_browser_profile_rules():
    req = AgentTaskCreateRequest(
        definition_id="deep_research_agent",
        objective="Browse",
        llm_model="test/model",
        browser_access_mode="ask",
    )
    assert SubagentProfileId.BROWSER in req.enabled_profiles