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
    )
    from app.runtime.adapter import RuntimeInvocationContext

    context = RuntimeInvocationContext(
        embedding_model="embed",
        resolved_spec={
            "config": {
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
async def test_hermes_prepare_request_persists_failed_prefetch_metadata(monkeypatch):
    from app.product_orchestration.repository import AgentWorkflowRepository
    from app.services import agent_task_runtime

    adapter = HermesRuntimeAdapter(base_url="http://hermes.test")
    outcome = {
        "attempted": True,
        "canvas_emit_enabled": True,
        "document_inspection_enabled": True,
        "records": [
            {
                "document_id": "a" * 32,
                "status": "failed",
                "error": {"code": "inspect_failed"},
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
    persisted: dict[str, object] = {}

    async def capture_metadata(_self, run_id: str, fields: dict):
        persisted.update(fields)
        persisted["run_id"] = run_id

    monkeypatch.setattr(
        AgentWorkflowRepository,
        "update_run_metadata_fields",
        capture_metadata,
    )
    request = AgentRuntimeRequest(
        run_id="run-failed-prefetch",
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
    )
    from app.runtime.adapter import RuntimeInvocationContext

    context = RuntimeInvocationContext(
        embedding_model="embed",
        resolved_spec={
            "config": {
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
    assert prepared.input.get("document_visual_inspection") == outcome
    await agent_task_runtime.persist_document_visual_inspection_metadata(
        request.run_id,
        prepared.input,
    )
    assert persisted.get("run_id") == "run-failed-prefetch"
    assert dict(persisted.get("document_visual_inspection") or {})["records"][0]["status"] == "failed"


@pytest.mark.asyncio
async def test_execute_claimed_task_persistence_chain_writes_failed_prefetch_to_run(
    test_session_maker, sample_thread,
):
    from app.product_orchestration.repository import AgentWorkflowRepository
    from app.services.agent_task_runtime import persist_document_visual_inspection_metadata
    from test_agent_task_runtime_projection_pytest import _task_and_run

    _task, run = await _task_and_run(test_session_maker, sample_thread)
    outcome = {
        "attempted": True,
        "records": [{"document_id": "b" * 32, "status": "failed", "error": {"code": "inspect_failed"}}],
    }
    await persist_document_visual_inspection_metadata(
        run.id,
        {"document_visual_inspection": outcome},
    )
    refreshed = await AgentWorkflowRepository().get_run(run.id)
    stored = dict((refreshed.run_metadata_json or {}).get("document_visual_inspection") or {})
    assert stored["records"][0]["status"] == "failed"