from __future__ import annotations

import pytest

from langgraph_runtime.agent.tool_registry import NODE_DEEP_RESEARCH_SUBAGENT, validate_tool_call_allowed
from langgraph_runtime.adapter import LangGraphRuntimeAdapter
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

    docs = _thread_documents_from_tool_outputs([{
        "ok": True,
        "trace": {"tool_name": "browser_save_to_thread"},
        "sources": [{"file_hash": "abc123", "title": "Saved page", "url": "https://example.com"}],
    }])
    assert docs == [{"document_id": "abc123", "file_name": "Saved page"}]


@pytest.mark.asyncio
async def test_scheduler_blocks_browser_researcher_when_mode_off():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from langgraph_runtime.workflows.deep_research_nodes import deep_task_scheduler

    blocked: list[str] = []
    ready_todo = SimpleNamespace(
        id="todo-browser",
        profile_id="browser_researcher",
        status="pending",
        attempt=0,
    )

    class Services:
        events = None

        async def budget_boundary(self):
            return None

        async def budget_snapshot(self):
            return {}

        async def pending_course_corrections(self):
            return []

        async def schedule_ready(self, _task_id, limit=4):
            return [ready_todo]

        async def block_todos(self, _task_id, todo_ids, reason=""):
            blocked.extend(todo_ids)

        async def list_todos(self, _task_id):
            return [ready_todo]

    state = {
        "agent_task_id": "task-1",
        "browser_access_mode": "off",
        "task_limits": {"max_concurrency": 2, "max_fanout": 2},
    }
    result = await deep_task_scheduler(state, {"configurable": {
        "deep_research_services_factory": lambda _s, _c: Services(),
    }})
    assert blocked == ["todo-browser"]
    assert result["task_work_items"] == []


@pytest.mark.asyncio
async def test_scheduler_serializes_multiple_browser_researcher_todos():
    from types import SimpleNamespace

    from langgraph_runtime.workflows.deep_research_nodes import deep_task_scheduler

    first = SimpleNamespace(id="b1", profile_id="browser_researcher", status="pending", attempt=0)
    second = SimpleNamespace(id="b2", profile_id="browser_researcher", status="pending", attempt=0)

    class Services:
        events = None

        async def budget_boundary(self):
            return None

        async def budget_snapshot(self):
            return {}

        async def pending_course_corrections(self):
            return []

        async def schedule_ready(self, _task_id, limit=4):
            return [first, second]

        async def block_todos(self, *_args, **_kwargs):
            return None

        async def list_todos(self, _task_id):
            return [first, second]

    state = {
        "agent_task_id": "task-1",
        "browser_access_mode": "on",
        "task_limits": {"max_concurrency": 4, "max_fanout": 4},
    }
    result = await deep_task_scheduler(state, {"configurable": {
        "deep_research_services_factory": lambda _s, _c: Services(),
    }})
    browser_items = [
        item for item in result["task_work_items"]
        if item["todo"]["profile_id"] == "browser_researcher"
    ]
    assert len(browser_items) == 1
    assert browser_items[0]["todo"]["id"] == "b1"