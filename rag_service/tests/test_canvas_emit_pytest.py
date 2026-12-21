from unittest.mock import AsyncMock

import pytest

from app.models.canvas import admit_canvas_spec, parse_canvas_spec
from app.services.tool_approval import invocation_policies
from app.tools.context import ToolInvocationContext
from app.tools.research_canvas import ResearchCanvasRequest, invoke_research_canvas
from tests.test_canvas_spec_pytest import valid_spec


def test_admit_canvas_spec_rejects_missing_citations():
    payload = {
        "schema_version": 1,
        "title": "No citations",
        "sections": [
            {
                "title": "Empty",
                "blocks": [{"type": "stat", "value": "1", "label": "One"}],
            }
        ],
    }
    spec = parse_canvas_spec(payload)
    try:
        admit_canvas_spec(spec, thread_file_hashes={"file-a"})
    except Exception as exc:
        assert "missing_citations" in getattr(exc, "code", "") or "citation" in str(exc)
    else:
        raise AssertionError("canvases without citations must be rejected")


def test_hitl_canvas_publish_asks_before_durable_write():
    policies = invocation_policies({"hitl_canvas_publish": True})
    assert policies["research_canvas"] == {"mode": "ask", "scope": "run"}
    assert "research_canvas" not in invocation_policies({})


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