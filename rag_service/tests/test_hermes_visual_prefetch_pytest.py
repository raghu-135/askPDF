import os
from unittest.mock import AsyncMock

import pytest

from app.agent.canvas_v2_authoring import apply_canvas_v2_authoring, canvas_v2_authoring_section
from app.runtime.hermes_adapter import HermesRuntimeAdapter
from app.services.document_visual_prefetch import prefetch_document_visual_inspection
from app.tools.context import ToolInvocationContext
from runtime_protocol.contracts import AgentRuntimeRequest, RuntimeTaskContext


def test_apply_canvas_v2_authoring_for_research_canvas_id():
    updated = apply_canvas_v2_authoring({
        "allowed_tool_ids": ["research_canvas"],
        "system_prompt": "Base",
    })
    assert "PdfFigure" in str(updated.get("system_prompt") or "")
    assert canvas_v2_authoring_section(["research_canvas"])


@pytest.mark.asyncio
async def test_prefetch_persists_failed_inspect_outcome(monkeypatch):
    doc_hash = "b" * 32

    async def boom(*_args, **_kwargs):
        raise RuntimeError("inspect transport failed")

    monkeypatch.setattr(
        "app.services.document_visual_prefetch.inspect_document",
        AsyncMock(side_effect=boom),
    )
    outcome = await prefetch_document_visual_inspection(
        allowed_tool_ids=["inspect_document", "research_canvas"],
        documents=[{"file_hash": doc_hash}],
        context=ToolInvocationContext(thread_id="thread-1", run_id="run-1", embedding_model="embed"),
    )
    assert outcome["attempted"] is True
    assert outcome["records"][0]["status"] == "failed"
    assert outcome["records"][0]["document_id"] == doc_hash


@pytest.mark.asyncio
async def test_hermes_prepare_request_injects_visual_section(monkeypatch):
    adapter = HermesRuntimeAdapter(base_url="http://hermes.test")
    outcome = {
        "attempted": True,
        "canvas_emit_enabled": True,
        "document_inspection_enabled": True,
        "records": [
            {
                "document_id": "a" * 32,
                "status": "ok",
                "page_count": 1,
                "visual_assets": [{"asset_id": "fig-1", "kind": "figure", "page": 1, "caption": ""}],
            }
        ],
    }
    monkeypatch.setattr(
        "app.services.document_visual_prefetch.prefetch_document_visual_inspection_for_context",
        AsyncMock(return_value=outcome),
    )
    monkeypatch.setattr(
        "app.runtime.hermes_adapter.issue_execution_context_token",
        lambda *args, **kwargs: "token",
    )
    monkeypatch.setattr(
        "app.runtime.vision_tools.filter_tools_for_model_capabilities",
        AsyncMock(side_effect=lambda tools, **kwargs: tools),
    )
    monkeypatch.setattr(
        "app.services.tool_approval.invocation_policies",
        lambda *args, **kwargs: {},
    )
    request = AgentRuntimeRequest(
        run_id="run-1",
        thread_id="thread-1",
        definition_id="hermes_rag_agent",
        framework="hermes",
        builder_id="hermes_agent",
        input={"question": "Objective"},
        task_id="task-1",
    )
    task_context = RuntimeTaskContext(
        task_id="task-1",
        context_data={"documents": [{"file_hash": "a" * 32}]},
        permissions={
            "browser_access_mode": "off",
            "use_browser_access": False,
            "use_web_search": False,
            "web_search_mode": "off",
        },
    )
    from app.runtime.adapter import RuntimeInvocationContext

    context = RuntimeInvocationContext(
        embedding_model="embed",
        resolved_spec={
            "config": {
                "browser_access_mode": "off",
                "mcp": {"allowed_tool_ids": ["inspect_document", "research_canvas"]},
            },
            "managed_profile": {
                "mcp": {"allowed_tool_ids": ["inspect_document", "research_canvas"]},
                "model_policy": {"model": "openai/gpt-4.1-mini"},
            },
        },
        task_context=task_context,
    )
    prepared = await adapter.prepare_request(request, context=context)
    assert "fig-1" in str(prepared.input.get("question") or "")
    assert prepared.input.get("document_visual_inspection") == outcome


@pytest.mark.asyncio
async def test_execute_claimed_task_writes_failed_prefetch_metadata_to_run(
    test_session_maker, sample_thread, monkeypatch,
):
    import uuid

    from app.db.models_sqlmodel import AgentWorkflow
    from app.product_orchestration.builtin_workflows import load_builtin_workflows
    from app.product_orchestration.repository import AgentWorkflowRepository
    from app.services import agent_task_repository as repository
    from app.services.agent_task_runtime import execute_claimed_task
    from runtime_protocol.contracts import AgentRuntimeResult
    from tests.test_agent_task_turns_pytest import _config

    from app.runtime.hermes_adapter import HermesRuntimeAdapter
    from app.runtime.http_adapter import HttpLangGraphRuntimeAdapter
    from tests.conftest import _patch_fake_langgraph_runtime
    from tests.support.fake_runtime import FakeRuntimeServer

    payload = next(item for item in load_builtin_workflows() if item["builtin_key"] == "hermes_rag_agent")
    hermes_profiles = {
        value.strip()
        for value in os.environ.get("COMPOSE_PROFILES", "").split(",")
        if value.strip()
    }
    hermes_profiles.add("hermes")
    monkeypatch.setenv("COMPOSE_PROFILES", ",".join(sorted(hermes_profiles)))
    monkeypatch.setenv("HERMES_RUNTIME_URL", "http://fake-hermes-runtime")
    fake_hermes_runtime = FakeRuntimeServer()
    fake_langgraph_runtime = FakeRuntimeServer()
    _patch_fake_langgraph_runtime(
        monkeypatch,
        HttpLangGraphRuntimeAdapter(
            base_url="http://fake-langgraph-runtime",
            client=fake_langgraph_runtime.client(),
        ),
        extra_adapters=[
            HermesRuntimeAdapter(
                base_url="http://fake-hermes-runtime",
                client=fake_hermes_runtime.client(),
            ),
        ],
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentWorkflow(
                id="hermes_rag_agent",
                name="Hermes RAG",
                description="test",
                visibility="builtin",
                is_builtin=True,
                framework=payload["framework"],
                builder_id=payload["builder_id"],
                category=payload.get("category"),
                schema_version=1,
                spec_json=payload["spec_json"],
                metadata_json={"version": 1},
            ))
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id="admin",
        workflow_id="hermes_rag_agent",
        objective="Prefetch on execute",
        idempotency_key=str(uuid.uuid4()),
        config=_config(),
    )
    task, _, _ = await repository.apply_command(
        task.id, action="start", idempotency_key="start-prefetch", expected_version=task.version,
    )
    claimed = await repository.claim_next_task("prefetch-worker")
    assert claimed is not None
    outcome = {
        "attempted": True,
        "records": [{"document_id": "c" * 32, "status": "failed", "error": {"code": "inspect_failed"}}],
    }
    monkeypatch.setattr(
        "app.services.document_visual_prefetch.prefetch_document_visual_inspection_for_context",
        AsyncMock(return_value=outcome),
    )
    monkeypatch.setattr(
        "app.runtime.hermes_adapter.issue_execution_context_token",
        lambda *args, **kwargs: "token",
    )
    monkeypatch.setattr(
        "app.runtime.vision_tools.filter_tools_for_model_capabilities",
        AsyncMock(side_effect=lambda tools, **kwargs: tools),
    )
    monkeypatch.setattr(
        "app.services.tool_approval.invocation_policies",
        lambda *args, **kwargs: {},
    )

    async def stop_after_start(*_args, **kwargs):
        return AgentRuntimeResult(status="completed", usage={})

    monkeypatch.setattr("app.services.agent_task_runtime._invoke_task_runtime", stop_after_start)

    await execute_claimed_task(task.id, "prefetch-worker")

    run = await repository.get_task_run(task.id)
    assert run is not None
    refreshed = await AgentWorkflowRepository().get_run(run.id)
    stored = dict((refreshed.run_metadata_json or {}).get("document_visual_inspection") or {})
    assert stored["records"][0]["status"] == "failed"