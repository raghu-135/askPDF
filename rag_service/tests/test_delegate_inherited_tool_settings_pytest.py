"""Delegated children must inherit parent web-search approval settings."""

from __future__ import annotations

import pytest

from app.services import tool_approval
from app.tools.context import ToolInvocationContext
from runtime_protocol.delegation_inheritance import merge_delegate_inherited_tool_settings
from runtime_protocol.tool_approval import ApprovalMode


def test_legacy_parent_knobs_merge_to_ask_web_mode():
    inherited = merge_delegate_inherited_tool_settings(
        {"use_web_search": True, "hitl_web_approval": True},
    )
    assert inherited["web_search_mode"] == "ask"
    assert inherited["hitl_web_approval"] is True


def test_delegated_child_config_compiles_ask_web_policy():
    inherited = merge_delegate_inherited_tool_settings({"web_search_mode": "ask", "use_web_search": True})
    child_config = {
        "use_web_search": True,
        "browser_access_mode": "off",
        "allowed_tool_ids": ["live_web_recon"],
        **inherited,
    }
    policies = tool_approval.invocation_policies(child_config)
    assert policies["search_web"]["mode"] == ApprovalMode.ASK.value


@pytest.mark.asyncio
async def test_delegated_child_web_search_under_ask_interrupts_before_execution(monkeypatch):
    inherited = merge_delegate_inherited_tool_settings({"web_search_mode": "ask", "use_web_search": True})
    child_config = {
        "use_web_search": True,
        "browser_access_mode": "off",
        "allowed_tool_ids": ["live_web_recon"],
        **inherited,
    }
    policies = tool_approval.invocation_policies(child_config)
    context = ToolInvocationContext(
        run_id="child-run",
        thread_id="thread-1",
        extensions={"tool_approval_policy": policies},
    )
    mode, pending = await tool_approval.check_tool_approval(
        "search_web",
        {"query": "latest benchmark"},
        context,
        invocation_id="call-delegated-1",
    )
    assert mode is ApprovalMode.ASK
    assert isinstance(pending, dict)
    proposed = pending.get("proposed_tool") if isinstance(pending.get("proposed_tool"), dict) else {}
    assert proposed.get("name") == "search_web"
    assert pending.get("type") == "tool_approval"