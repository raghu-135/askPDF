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
    from app.models.deep_research import normalize_enabled_profiles_for_task_policy

    workflow = next(item for item in load_builtin_workflows() if item["builtin_key"] == "deep_research_agent")
    policy_profiles = set(workflow["spec_json"]["config"]["task_policy"]["profiles"])
    profiles = normalize_enabled_profiles_for_task_policy(
        list(req.enabled_profiles),
        web_search_mode=req.web_search_mode,
        browser_access_mode=req.browser_access_mode,
        policy_profile_ids=policy_profiles,
    )
    assert SubagentProfileId.BROWSER in profiles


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


def test_normalize_profiles_rejects_browser_on_hermes_definition():
    from app.models.deep_research import normalize_enabled_profiles_for_task_policy

    hermes_profiles = {
        "document_researcher",
        "memory_researcher",
        "evidence_critic",
    }
    with pytest.raises(ValueError, match="browser_researcher is not supported"):
        normalize_enabled_profiles_for_task_policy(
            [SubagentProfileId.DOCUMENT, SubagentProfileId.BROWSER, SubagentProfileId.CRITIC],
            web_search_mode="off",
            browser_access_mode="on",
            policy_profile_ids=hermes_profiles,
        )


def test_normalize_profiles_keeps_hermes_trio_when_browser_on():
    from app.models.deep_research import normalize_enabled_profiles_for_task_policy

    hermes_profiles = {
        "document_researcher",
        "memory_researcher",
        "evidence_critic",
    }
    profiles = normalize_enabled_profiles_for_task_policy(
        [SubagentProfileId.DOCUMENT, SubagentProfileId.MEMORY, SubagentProfileId.CRITIC],
        web_search_mode="off",
        browser_access_mode="on",
        policy_profile_ids=hermes_profiles,
    )
    assert [profile.value for profile in profiles] == [
        "document_researcher",
        "memory_researcher",
        "evidence_critic",
    ]


def test_task_runtime_permissions_fail_closed_without_frozen_mode():
    from app.services.agent_task_runtime import _task_runtime_permissions

    with pytest.raises(ValueError, match="task_configuration_invalid"):
        _task_runtime_permissions({"use_web_search": False})


@pytest.mark.asyncio
async def test_hermes_builder_resolve_requires_frozen_browser_mode():
    from app.runtime.hermes_builder import HermesBuilderProvider
    from runtime_protocol.contracts import AgentDefinition

    provider = HermesBuilderProvider()
    spec = next(item["spec_json"] for item in load_builtin_workflows() if item["builtin_key"] == "hermes_rag_agent")
    definition = AgentDefinition("hermes_rag_agent", "hermes", "hermes_agent")
    resolved = await provider.resolve(definition, spec, request_overrides={"llm_model": "test/model"})
    assert resolved["config"]["browser_access_mode"] == "off"
    spec_missing_mode = {
        **spec,
        "config": {key: value for key, value in spec["config"].items() if key != "browser_access_mode"},
    }
    with pytest.raises(ValueError, match="task_configuration_invalid"):
        await provider.resolve(definition, spec_missing_mode, request_overrides={"llm_model": "test/model"})


@pytest.mark.asyncio
async def test_http_adapter_includes_browser_tools_when_frozen_mode_on(monkeypatch):
    from app.mcp.execution_context_token import decode_execution_context_token
    from app.runtime.adapter import RuntimeInvocationContext
    from app.runtime.http_adapter import HttpLangGraphRuntimeAdapter
    from runtime_protocol.contracts import AgentRuntimeRequest, RuntimeTaskContext
    from app.services.tool_approval import BROWSER_MCP_TOOL_NAMES

    monkeypatch.setenv("MCP_EXECUTION_CONTEXT_SECRET", "x" * 32)
    monkeypatch.setenv("HERMES_MODEL_CONTEXT_LENGTH", "64000")
    adapter = HttpLangGraphRuntimeAdapter("http://runtime")
    workflow = next(item for item in load_builtin_workflows() if item["builtin_key"] == "deep_research_agent")
    allowed = workflow["spec_json"]["config"]["allowed_tool_ids"]
    request = AgentRuntimeRequest(
        run_id="run-browser-on",
        thread_id="thread-1",
        task_id="task-1",
        definition_id="deep_research_agent",
        framework="langgraph",
        builder_id="langgraph_graph",
        input={"question": "Browse"},
        options={},
    )
    task_context = RuntimeTaskContext(
        task_id="task-1",
        objective="Browse",
        permissions={
            "browser_access_mode": "on",
            "use_browser_access": True,
            "use_web_search": False,
            "web_search_mode": "off",
        },
        limits={},
    )
    prepared = await adapter.prepare_request(
        request,
        context=RuntimeInvocationContext(
            embedding_model="BAAI/bge-m3",
            resolved_spec={
                "config": {
                    "use_reranker": False,
                    "allowed_tool_ids": allowed,
                    "browser_access_mode": "on",
                    "use_browser_access": True,
                    "use_web_search": False,
                },
            },
            task_context=task_context,
        ),
    )
    token = prepared.input["mcp_execution_context_token"]
    ctx = decode_execution_context_token(token, tool_name="browser_navigate")
    assert ctx.use_browser_access is True
    for tool_name in BROWSER_MCP_TOOL_NAMES:
        decode_execution_context_token(token, tool_name=tool_name)
    await adapter.aclose()


@pytest.mark.asyncio
async def test_http_adapter_omits_browser_tools_when_frozen_mode_off(monkeypatch):
    from app.mcp.execution_context_token import decode_execution_context_grant
    from app.runtime.adapter import RuntimeInvocationContext
    from app.runtime.http_adapter import HttpLangGraphRuntimeAdapter
    from runtime_protocol.contracts import AgentRuntimeRequest, RuntimeTaskContext
    from app.services.tool_approval import BROWSER_MCP_TOOL_NAMES

    monkeypatch.setenv("MCP_EXECUTION_CONTEXT_SECRET", "x" * 32)
    monkeypatch.setenv("HERMES_MODEL_CONTEXT_LENGTH", "64000")
    adapter = HttpLangGraphRuntimeAdapter("http://runtime")
    workflow = next(item for item in load_builtin_workflows() if item["builtin_key"] == "deep_research_agent")
    allowed = workflow["spec_json"]["config"]["allowed_tool_ids"]
    request = AgentRuntimeRequest(
        run_id="run-browser-off",
        thread_id="thread-1",
        task_id="task-2",
        definition_id="deep_research_agent",
        framework="langgraph",
        builder_id="langgraph_graph",
        input={"question": "Read docs"},
        options={},
    )
    task_context = RuntimeTaskContext(
        task_id="task-2",
        objective="Read docs",
        permissions={
            "browser_access_mode": "off",
            "use_browser_access": False,
            "use_web_search": False,
            "web_search_mode": "off",
        },
        limits={},
    )
    prepared = await adapter.prepare_request(
        request,
        context=RuntimeInvocationContext(
            embedding_model="BAAI/bge-m3",
            resolved_spec={
                "config": {
                    "use_reranker": False,
                    "allowed_tool_ids": allowed,
                    "browser_access_mode": "off",
                    "use_web_search": False,
                },
            },
            task_context=task_context,
        ),
    )
    from app.mcp.execution_context_token import decode_execution_context_token

    _, granted = decode_execution_context_grant(prepared.input["mcp_execution_context_token"])
    assert not set(BROWSER_MCP_TOOL_NAMES) & set(granted)
    ctx = decode_execution_context_token(
        prepared.input["mcp_execution_context_token"],
        tool_name="search_knowledge",
    )
    assert ctx.use_browser_access is False
    await adapter.aclose()


def test_make_tool_error_result_preserves_browser_capture_client_code():
    from app.agent.tool_contract import make_tool_error_result
    from app.services.browser_capture_client import BrowserCaptureClientError

    err = BrowserCaptureClientError("browser_session_busy", "locked", status_code=503)
    result = make_tool_error_result(tool_name="browser_navigate", error=err, context=None)
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "browser_session_busy"


@pytest.mark.asyncio
async def test_hermes_create_http_freezes_browser_mode_and_hermes_trio(
    async_api_client,
    test_session_maker,
    sample_thread,
):
    from tests.test_agent_task_plan_review_api_pytest import _seed_hermes_workflow

    await _seed_hermes_workflow(test_session_maker)
    response = await async_api_client.post(
        f"/api/threads/{sample_thread.id}/agent-tasks",
        headers={"Idempotency-Key": "hermes-browser-on-create"},
        json={
            "definition_id": "hermes_rag_agent",
            "objective": "Research with browser",
            "llm_model": "openai/gpt-4.1-mini",
            "browser_access_mode": "on",
            "web_search_mode": "off",
        },
    )
    assert response.status_code == 201, response.text
    config = response.json()["task"]["configuration"]
    assert config["browser_access_mode"] == "on"
    assert set(config["enabled_profiles"]) == {
        "document_researcher",
        "memory_researcher",
        "evidence_critic",
    }
    assert "browser_researcher" not in config["enabled_profiles"]


@pytest.mark.asyncio
async def test_langgraph_create_http_includes_browser_researcher_when_mode_on(
    async_api_client,
    test_session_maker,
    sample_thread,
):
    from tests.test_agent_task_turns_pytest import _seed_workflow

    await _seed_workflow(test_session_maker)
    response = await async_api_client.post(
        f"/api/threads/{sample_thread.id}/agent-tasks",
        headers={"Idempotency-Key": "lg-browser-on-create"},
        json={
            "definition_id": "deep_research_agent",
            "objective": "Browse the web",
            "llm_model": "openai/gpt-4.1-mini",
            "browser_access_mode": "on",
            "web_search_mode": "off",
        },
    )
    assert response.status_code == 201, response.text
    profiles = response.json()["task"]["configuration"]["enabled_profiles"]
    assert "browser_researcher" in profiles


@pytest.mark.asyncio
async def test_create_http_rejects_browser_researcher_on_hermes(async_api_client, test_session_maker, sample_thread):
    from tests.test_agent_task_plan_review_api_pytest import _seed_hermes_workflow

    await _seed_hermes_workflow(test_session_maker)
    response = await async_api_client.post(
        f"/api/threads/{sample_thread.id}/agent-tasks",
        headers={"Idempotency-Key": "hermes-explicit-browser-profile"},
        json={
            "definition_id": "hermes_rag_agent",
            "objective": "Bad profile",
            "llm_model": "openai/gpt-4.1-mini",
            "browser_access_mode": "on",
            "web_search_mode": "off",
            "enabled_profiles": ["document_researcher", "browser_researcher", "evidence_critic"],
        },
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "agent_definition_configuration_invalid"


@pytest.mark.asyncio
async def test_browser_save_to_thread_queues_browser_file_with_metadata(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    from unittest.mock import AsyncMock

    from app.db import FileSourceType
    from app.tools.browser_workspace import EmptyBrowserRequest, browser_save_to_thread
    from app.tools.context import ToolInvocationContext

    captured: list[dict] = []

    valid_hash = "a" * 64

    async def fake_capture():
        return {
            "url": "https://example.com/page",
            "title": "Example",
            "file_hash": valid_hash,
        }

    monkeypatch.setattr("app.tools.browser_workspace.capture_current_page", fake_capture)
    monkeypatch.setattr(
        "app.tools.browser_workspace._ingest_capture_pdf_to_content_store",
        AsyncMock(return_value=None),
    )
    async def capture_queue(**kwargs):
        captured.append(kwargs)

    monkeypatch.setattr("app.tools.browser_workspace.queue_file_processing", capture_queue)

    context = ToolInvocationContext(
        thread_id=sample_thread.id,
        use_browser_access=True,
    )
    result = await browser_save_to_thread(EmptyBrowserRequest(), context)
    assert result.ok is True
    assert captured
    assert captured[0]["source_type"] == FileSourceType.BROWSER.value
    assert captured[0]["indexing_metadata"]["source_kind"] == "browser_capture"
    assert captured[0]["file_hash"] == valid_hash


@pytest.mark.asyncio
async def test_ensure_task_run_preserves_frozen_browser_over_thread_settings(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    import os

    from app.db import update_thread_settings
    from app.runtime.hermes_adapter import HermesRuntimeAdapter
    from app.runtime.http_adapter import HttpLangGraphRuntimeAdapter
    from app.services import agent_task_repository as repository
    from app.services.agent_task_runtime import ensure_task_run
    from tests.conftest import _patch_fake_langgraph_runtime
    from tests.support.fake_runtime import FakeRuntimeServer
    from tests.test_agent_task_turns_pytest import _config, _seed_workflow

    await _seed_workflow(test_session_maker)
    await update_thread_settings(
        sample_thread.id,
        {"browser_access_mode": "off", "use_browser_access": False},
    )
    config = dict(_config())
    config.update({
        "browser_access_mode": "on",
        "use_browser_access": True,
        "enabled_profiles": [
            "document_researcher",
            "web_researcher",
            "memory_researcher",
            "browser_researcher",
            "evidence_critic",
        ],
    })
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id="admin",
        workflow_id="deep_research_agent",
        objective="Frozen browser on",
        idempotency_key="ensure-run-browser-on",
        config=config,
    )
    fake_runtime = FakeRuntimeServer()
    fake_hermes_runtime = FakeRuntimeServer()
    monkeypatch.setenv("LANGGRAPH_RUNTIME_URL", "http://fake-langgraph-runtime")
    monkeypatch.setenv("LANGGRAPH_RUNTIME_TOKEN", "test-langgraph-runtime-token-32-characters")
    monkeypatch.setenv("HERMES_RUNTIME_URL", "http://fake-hermes-runtime")
    hermes_profiles = {
        value.strip()
        for value in os.environ.get("COMPOSE_PROFILES", "").split(",")
        if value.strip()
    }
    hermes_profiles.add("hermes")
    monkeypatch.setenv("COMPOSE_PROFILES", ",".join(sorted(hermes_profiles)))
    fake_adapter = HttpLangGraphRuntimeAdapter(
        base_url="http://fake-langgraph-runtime",
        client=fake_runtime.client(),
    )
    hermes_adapter = HermesRuntimeAdapter(
        base_url="http://fake-hermes-runtime",
        client=fake_hermes_runtime.client(),
    )
    _patch_fake_langgraph_runtime(monkeypatch, fake_adapter, extra_adapters=[hermes_adapter])

    run = await ensure_task_run(task.id)
    frozen = dict(run.resolved_spec_json or {}).get("config") or {}
    assert frozen.get("browser_access_mode") == "on"
    assert frozen.get("use_browser_access") is True
    assert "browser_researcher" in list(frozen.get("task_policy", {}).get("profiles") or [])