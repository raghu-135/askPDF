import uuid
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from app.db import connection_sqlmodel
from app.db.models_sqlmodel import AgentTaskArtifact
from app.models.canvas_v2 import CanvasSpecV2
from app.services.canvas_v2_pipeline import CanvasPipelineResult
from app.tools.context import ToolInvocationContext
from app.tools.research_canvas import ResearchCanvasRequest, invoke_research_canvas


def _mdx() -> str:
    return (
        "# Report\n\n"
        "Findings with enough length to satisfy canvas validation in the automated test harness. "
        "<Cite id=\"src_doc_a\"/>"
    )


@pytest.mark.asyncio
async def test_research_canvas_links_task_from_mcp_task_id_extension(sample_thread, monkeypatch):
    task_id = str(uuid.uuid4())
    run_id = str(uuid.uuid4())
    mock_service = AsyncMock()
    mock_service.create = AsyncMock(return_value={"id": "canvas-linked", "title": "Linked"})

    spec = CanvasSpecV2(
        format="mdx",
        title="Linked",
        source=_mdx(),
        compiled_script="/* compiled */",
        citations=[],
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.compile_canvas_v2_source",
        AsyncMock(return_value=CanvasPipelineResult(spec=spec, validation=None)),
    )
    monkeypatch.setattr("app.tools.research_canvas.CanvasService", lambda: mock_service)
    monkeypatch.setattr("app.tools.research_canvas.ensure_deep_task_canvas_chat_turn", AsyncMock())
    monkeypatch.setattr("app.tools.research_canvas._thread_canvas_format", AsyncMock(return_value="mdx"))
    monkeypatch.setattr("app.tools.research_canvas._thread_settings", AsyncMock(return_value={}))
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_research_canvas_citation_context",
        AsyncMock(return_value=({}, {"src_doc_a"})),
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

    context = ToolInvocationContext(
        thread_id=sample_thread.id,
        run_id=run_id,
        extensions={"task_id": task_id},
    )
    result = await invoke_research_canvas(
        ResearchCanvasRequest(operation="create", title="Linked", source=_mdx()),
        context,
    )
    assert result.ok is True
    assert mock_service.create.await_args.kwargs["task_id"] == task_id


@pytest.mark.asyncio
async def test_research_canvas_ordinary_chat_stores_without_task_fk(sample_thread, monkeypatch):
    """LangGraph token_task_id falls back to run_id when no agent task exists."""

    run_id = str(uuid.uuid4())
    spec = CanvasSpecV2(
        format="mdx",
        title="Chat canvas",
        source=_mdx(),
        compiled_script="/* compiled */",
        citations=[],
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.compile_canvas_v2_source",
        AsyncMock(return_value=CanvasPipelineResult(spec=spec, validation=None)),
    )
    monkeypatch.setattr("app.tools.research_canvas._thread_canvas_format", AsyncMock(return_value="mdx"))
    monkeypatch.setattr("app.tools.research_canvas._thread_settings", AsyncMock(return_value={}))
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_research_canvas_citation_context",
        AsyncMock(return_value=({}, {"src_doc_a"})),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_quoted_canvas_supersedes_id",
        AsyncMock(return_value=(None, False)),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.resolve_publish_supersedes_id",
        AsyncMock(return_value=(None, False)),
    )

    context = ToolInvocationContext(
        thread_id=sample_thread.id,
        run_id=run_id,
        extensions={
            "task_id": run_id,
            "approval_task_id": None,
            "runtime": "langgraph",
        },
    )
    result = await invoke_research_canvas(
        ResearchCanvasRequest(operation="create", title="Chat canvas", source=_mdx()),
        context,
    )
    assert result.ok is True, result.error
    canvas_id = (result.artifacts or {}).get("canvas", {}).get("id")
    assert canvas_id
    async with connection_sqlmodel.async_session_maker() as session:
        artifact = (
            await session.execute(select(AgentTaskArtifact).where(AgentTaskArtifact.id == canvas_id))
        ).scalar_one()
    assert artifact.task_id is None