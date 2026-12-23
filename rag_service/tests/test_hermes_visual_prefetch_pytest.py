from unittest.mock import AsyncMock

import pytest

from app.agent.canvas_v2_authoring import apply_canvas_v2_authoring, canvas_v2_authoring_section
from app.runtime.hermes_adapter import HermesRuntimeAdapter
from runtime_protocol.contracts import AgentRuntimeRequest, RuntimeTaskContext


def test_apply_canvas_v2_authoring_for_research_canvas_id():
    updated = apply_canvas_v2_authoring({
        "allowed_tool_ids": ["research_canvas"],
        "system_prompt": "Base",
    })
    assert "PdfFigure" in str(updated.get("system_prompt") or "")
    assert canvas_v2_authoring_section(["research_canvas"])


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
        "app.runtime.hermes_adapter.filter_tools_for_model_capabilities",
        AsyncMock(side_effect=lambda tools, **kwargs: tools),
    )
    monkeypatch.setattr(
        "app.runtime.hermes_adapter.invocation_policies",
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
        thread_id="thread-1",
        permissions={},
        limits={},
        metadata={},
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