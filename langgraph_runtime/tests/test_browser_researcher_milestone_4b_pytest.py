from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from langgraph_runtime.agent.tool_registry import NODE_DEEP_RESEARCH_SUBAGENT, validate_tool_call_allowed
from langgraph_runtime.adapter import LangGraphRuntimeAdapter
from langgraph_runtime.models.deep_research import AgentTaskCreateRequest, SubagentProfileId
from langgraph_runtime.workflows.deep_research_execution import (
    CallbackCancellationToken,
    DeepResearchExecutionServices,
    TodoRecord,
)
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


def test_langgraph_adapter_permissions_fail_closed_without_frozen_mode():
    with pytest.raises(ValueError, match="task_configuration_invalid"):
        LangGraphRuntimeAdapter._task_browser_access_mode({})


def test_langgraph_create_request_browser_profile_rules():
    req = AgentTaskCreateRequest(
        definition_id="deep_research_agent",
        objective="Browse",
        llm_model="test/model",
        browser_access_mode="ask",
    )
    assert SubagentProfileId.BROWSER in req.enabled_profiles


def test_thread_documents_from_browser_save_outputs():
    from langgraph_runtime.workflows.deep_research_nodes import _thread_documents_from_tool_outputs

    file_hash = "a" * 32
    docs = _thread_documents_from_tool_outputs([{
        "ok": True,
        "trace": {"tool_name": "browser_save_to_thread"},
        "sources": [{"file_hash": file_hash, "title": "Saved page", "url": "https://example.com"}],
    }])
    assert docs == [{"document_id": file_hash, "file_name": "Saved page"}]


def _scheduler_services(*, schedule_ready, list_todos, block_todos=None) -> DeepResearchExecutionServices:
    services = DeepResearchExecutionServices(
        todos=None,
        artifacts=None,
        budgets=None,
        cancellation=CallbackCancellationToken(lambda: False),
        events=None,
        memory=None,
    )
    services.schedule_ready = schedule_ready
    services.list_todos = list_todos
    if block_todos is not None:
        services.block_todos = block_todos
    services.budget_snapshot = AsyncMock(return_value={})
    return services


@pytest.mark.asyncio
async def test_scheduler_blocks_browser_researcher_when_mode_off(monkeypatch):
    from langgraph_runtime.workflows import deep_research_nodes

    blocked: list[str] = []
    ready_todo = TodoRecord(id="todo-browser", profile_id="browser_researcher", attempt=0)

    async def block(_task_id, todo_ids, *, reason=""):
        blocked.extend(todo_ids)

    services = _scheduler_services(
        schedule_ready=AsyncMock(return_value=[ready_todo]),
        list_todos=AsyncMock(return_value=[ready_todo]),
        block_todos=block,
    )
    monkeypatch.setattr(deep_research_nodes, "services_from_config", lambda _config, _state: services)

    state = {
        "agent_task_id": "task-1",
        "browser_access_mode": "off",
        "task_limits": {"max_concurrency": 2, "max_fanout": 2},
    }
    result = await deep_research_nodes.deep_task_scheduler(state, {"configurable": {}})
    assert blocked == ["todo-browser"]
    assert result["task_work_items"] == []


@pytest.mark.asyncio
async def test_scheduler_serializes_multiple_browser_researcher_todos(monkeypatch):
    from langgraph_runtime.workflows import deep_research_nodes

    first = TodoRecord(id="b1", profile_id="browser_researcher", attempt=0)
    second = TodoRecord(id="b2", profile_id="browser_researcher", attempt=0)
    services = _scheduler_services(
        schedule_ready=AsyncMock(return_value=[first, second]),
        list_todos=AsyncMock(return_value=[first, second]),
        block_todos=AsyncMock(),
    )
    monkeypatch.setattr(deep_research_nodes, "services_from_config", lambda _config, _state: services)

    state = {
        "agent_task_id": "task-1",
        "browser_access_mode": "on",
        "task_limits": {"max_concurrency": 4, "max_fanout": 4},
    }
    result = await deep_research_nodes.deep_task_scheduler(state, {"configurable": {}})
    browser_items = [
        item for item in result["task_work_items"]
        if item["todo"]["profile_id"] == "browser_researcher"
    ]
    assert len(browser_items) == 1
    assert browser_items[0]["todo"]["id"] == "b1"