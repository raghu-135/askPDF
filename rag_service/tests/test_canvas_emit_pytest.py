import json
import uuid
from unittest.mock import AsyncMock

import pytest

from app.db.models_sqlmodel import AgentWorkflow
from app.services import agent_task_repository as repository
from app.services.tool_approval import invocation_policies
from app.tools.context import ToolInvocationContext
from app.tools.research_canvas import ResearchCanvasRequest, invoke_research_canvas


def _long_mdx(cite_id: str = "src_doc_a") -> str:
    return (
        "# Report\n\n"
        "Evidence synthesis with enough characters to pass validation gates in the test harness. "
        f"<Cite id=\"{cite_id}\"/>"
    )


def test_hitl_canvas_publish_asks_before_durable_write():
    policies = invocation_policies({"hitl_canvas_publish": True, "browser_access_mode": "off"})
    assert policies["research_canvas"] == {"mode": "ask", "scope": "run"}
    assert "research_canvas" not in invocation_policies({"browser_access_mode": "off"})


@pytest.mark.asyncio
async def test_research_canvas_rejects_forbidden_fetch(monkeypatch):
    monkeypatch.setattr(
        "app.services.canvas_run_citation_catalog.load_retrieval_source_rows",
        AsyncMock(return_value=[]),
    )
    create = AsyncMock()
    monkeypatch.setattr("app.tools.research_canvas.CanvasService.create", create)
    monkeypatch.setattr(
        "app.tools.research_canvas._thread_canvas_format",
        AsyncMock(return_value="mdx"),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas._thread_settings",
        AsyncMock(return_value={}),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.repair_canvas_source_via_llm",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.regenerate_canvas_mdx_via_llm",
        AsyncMock(return_value=None),
    )
    result = await invoke_research_canvas(
        ResearchCanvasRequest(
            operation="create",
            title="Bad",
            source="fetch('http://evil.example') " * 8,
            allowed_cite_ids=["src_x"],
            citation_catalog={
                "src_x": {"kind": "document", "file_hash": "a" * 32, "label": "Doc"},
            },
        ),
        ToolInvocationContext(thread_id="thread-1", run_id="run-1"),
    )
    assert result.ok is False
    assert result.error.code in {"invalid_canvas", "research_canvas_invalid_request"}
    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_research_canvas_supersedes_quoted_canvas(monkeypatch):
    from app.services.canvas_service import CanvasService

    monkeypatch.setattr(
        "app.services.canvas_run_citation_catalog.load_retrieval_source_rows",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas._thread_canvas_format",
        AsyncMock(return_value="mdx"),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas._thread_settings",
        AsyncMock(return_value={}),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.repair_canvas_source_via_llm",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.regenerate_canvas_mdx_via_llm",
        AsyncMock(return_value=None),
    )

    canvas_id = "41a7cdc2-1234-5678-9abc-def012345678"
    create = AsyncMock(return_value={"id": "canvas-2", "title": "Rev"})
    service = CanvasService()
    monkeypatch.setattr(service, "create", create)
    monkeypatch.setattr(
        service,
        "get",
        AsyncMock(
            return_value={
                "id": canvas_id,
                "title": "Prior",
                "status": "ok",
                "spec": {
                    "schema_version": 2,
                    "format": "mdx",
                    "title": "Prior",
                    "source": "# Prior\n\n<Cite id=\"src_x\"/>",
                    "compiled_script": "/* compiled */",
                    "citations": [],
                },
            }
        ),
    )
    monkeypatch.setattr("app.tools.research_canvas.CanvasService", lambda: service)
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_quoted_canvas_supersedes_id",
        AsyncMock(return_value=(canvas_id, [])),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_publish_supersedes_id",
        AsyncMock(return_value=(canvas_id, [])),
    )
    monkeypatch.setattr("app.tools.research_canvas.ensure_deep_task_canvas_chat_turn", AsyncMock())
    source = (
        "# Revised\n\n"
        "This paragraph is long enough for validation with grounded citations. "
        "<Cite id=\"src_x\"/>"
    )
    result = await invoke_research_canvas(
        ResearchCanvasRequest(
            operation="create",
            title="Rev",
            source=source,
            allowed_cite_ids=["src_x"],
            citation_catalog={
                "src_x": {"kind": "document", "file_hash": "a" * 32, "label": "Doc"},
            },
        ),
        ToolInvocationContext(
            thread_id="thread-1",
            run_id="run-1",
            extensions={"user_question": f"Revise canvas {canvas_id} please."},
        ),
    )
    assert result.ok is True
    assert create.await_args[0][1].supersedes_id == canvas_id
    assert create.await_args.kwargs.get("agent_run_id") == "run-1"


@pytest.mark.asyncio
async def test_research_canvas_publish_creates_deep_task_chat_turn(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    from app.db import get_thread_messages
    from app.db.models_sqlmodel import AgentRun
    from app.services.embedding_model_service import EmbeddingModelUnavailableError

    async with test_session_maker() as session:
        async with session.begin():
            session.add(
                AgentWorkflow(
                    id="canvas-chat-turn-workflow",
                    name=f"Canvas chat turn {uuid.uuid4()}",
                    description="canvas chat turn test",
                    visibility="builtin",
                    is_builtin=True,
                    framework="langgraph",
                    builder_id="langgraph_graph",
                    spec_json={"schema_version": 1, "workflow_id": "canvas-chat-turn-workflow"},
                )
            )
    task, _ = await repository.create_task(
        thread_id=sample_thread.id,
        project_id=sample_thread.project_id,
        user_id=None,
        workflow_id="canvas-chat-turn-workflow",
        objective="Publish a canvas",
        idempotency_key=str(uuid.uuid4()),
        config={
            "llm_model": "openai/gpt-4.1-mini",
            "context_window": 32768,
            "web_search_mode": "off",
            "browser_access_mode": "off",
        },
    )
    run = AgentRun(
        id=str(uuid.uuid4()),
        thread_id=task.thread_id,
        workflow_id=task.workflow_id,
        framework="langgraph",
        builder_id="langgraph_graph",
        resolved_spec_json={"schema_version": 1},
        run_metadata_json={"run_kind": "agent_task"},
    )
    async with test_session_maker() as session:
        async with session.begin():
            session.add(run)
    run = await repository.attach_run(task.id, run)

    monkeypatch.setattr(
        "app.services.agent_task_chat_publish.require_thread_embedding_ready",
        AsyncMock(side_effect=EmbeddingModelUnavailableError("skip indexing")),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_research_canvas_citation_context",
        AsyncMock(return_value=({"src_doc_a": {"kind": "document", "file_hash": "a" * 32, "label": "Doc"}}, {"src_doc_a"})),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_task_canvas_supersedes_id",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_quoted_canvas_supersedes_id",
        AsyncMock(return_value=(None, False)),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_publish_supersedes_id",
        AsyncMock(return_value=(None, False)),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas._thread_canvas_format",
        AsyncMock(return_value="mdx"),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas._thread_settings",
        AsyncMock(return_value={}),
    )

    catalog = {
        "src_doc_a": {"kind": "document", "file_hash": "a" * 32, "label": "Doc"},
    }
    context = ToolInvocationContext(
        thread_id=sample_thread.id,
        embedding_model=sample_thread.embedding_model,
        run_id=run.id,
        extensions={"task_id": task.id},
    )
    first = await invoke_research_canvas(
        ResearchCanvasRequest(
            operation="create",
            title="Published canvas",
            source=_long_mdx(),
            allowed_cite_ids=["src_doc_a"],
            citation_catalog=catalog,
        ),
        context,
    )
    assert first.ok is True, first.error
    canvas_id = (first.artifacts or {}).get("canvas", {}).get("id")
    assert canvas_id

    messages = await get_thread_messages(sample_thread.id)
    published = [
        message
        for message in messages
        if message.metadata.get("published_from_task") and message.role == "assistant"
    ]
    assert len(published) == 1
    metadata = published[0].metadata
    assert metadata.get("agent_task_id") == task.id
    assert metadata.get("research_canvas_id") == canvas_id
    first_turn_id = published[0].id

    second = await invoke_research_canvas(
        ResearchCanvasRequest(
            operation="create",
            title="Published canvas",
            source=_long_mdx() + "\n\nMore detail for idempotency.",
            allowed_cite_ids=["src_doc_a"],
            citation_catalog=catalog,
        ),
        context,
    )
    assert second.ok is True, second.error
    messages_after = await get_thread_messages(sample_thread.id)
    published_after = [
        message
        for message in messages_after
        if message.metadata.get("published_from_task") and message.role == "assistant"
    ]
    assert len(published_after) == 1
    assert published_after[0].id == first_turn_id