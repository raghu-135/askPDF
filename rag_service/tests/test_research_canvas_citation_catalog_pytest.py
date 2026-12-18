import uuid
from unittest.mock import AsyncMock

import pytest

from app.db.models_sqlmodel import AgentRun, AgentWorkflow, ToolInvocation
from app.tools.context import ToolInvocationContext
from app.tools.research_canvas import ResearchCanvasRequest, invoke_research_canvas


def _mdx(cite_id: str) -> str:
    return (
        "# Report\n\n"
        "Findings with enough length to satisfy canvas validation in the automated test harness. "
        f"<Cite id=\"{cite_id}\"/>"
    )


FILE_HASH = "c" * 32
SRC_ID = "src_run_evidence"


@pytest.mark.asyncio
async def test_research_canvas_resolves_catalog_from_run_tool_invocations(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    monkeypatch.setattr(
        "app.services.canvas_run_citation_catalog.async_session_maker",
        test_session_maker,
    )
    workflow_id = str(uuid.uuid4())
    run_id = str(uuid.uuid4())
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentWorkflow(
                id=workflow_id,
                name=workflow_id,
                framework="hermes",
                builder_id="hermes_agent",
                spec_json={},
            ))
            await session.flush()
            session.add(AgentRun(id=run_id, thread_id=sample_thread.id, workflow_id=workflow_id))
            session.add(ToolInvocation(
                id=str(uuid.uuid4()),
                run_id=run_id,
                invocation_id="search-call-1",
                tool_name="search_knowledge",
                argument_hash="hash",
                status="completed",
                result_json={
                    "ok": True,
                    "content": "evidence",
                    "sources": [],
                    "artifacts": {
                        "document_sources": [{
                            "source_id": SRC_ID,
                            "file_hash": FILE_HASH,
                            "file_name": "uploaded.pdf",
                            "page_start": 3,
                            "sentence_ids": ["5"],
                        }],
                    },
                },
            ))

    monkeypatch.setattr(
        "app.tools.research_canvas._thread_canvas_format",
        AsyncMock(return_value="mdx"),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas._thread_settings",
        AsyncMock(return_value={"llm_model": "test-model"}),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas.repair_canvas_source_via_llm",
        AsyncMock(return_value=None),
    )

    context = ToolInvocationContext(thread_id=sample_thread.id, run_id=run_id)
    created = await invoke_research_canvas(
        ResearchCanvasRequest(
            operation="create",
            title="Hermes canvas",
            source=_mdx(SRC_ID),
        ),
        context,
    )
    assert created.ok is True, getattr(created, "error", None)
    canvas = (created.artifacts or {}).get("canvas") or {}
    spec = canvas.get("spec") or {}
    citations = spec.get("citations") or []
    assert citations
    doc_citation = citations[0]
    assert doc_citation["cite_id"] == SRC_ID
    assert doc_citation["file_hash"] == FILE_HASH
    assert doc_citation["label"] == "uploaded.pdf"


@pytest.mark.asyncio
async def test_research_canvas_repair_receives_merged_allowed_from_catalog_only(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    monkeypatch.setattr(
        "app.services.canvas_run_citation_catalog.async_session_maker",
        test_session_maker,
    )
    workflow_id = str(uuid.uuid4())
    run_id = str(uuid.uuid4())
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentWorkflow(
                id=workflow_id,
                name=workflow_id,
                framework="hermes",
                builder_id="hermes_agent",
                spec_json={},
            ))
            await session.flush()
            session.add(AgentRun(id=run_id, thread_id=sample_thread.id, workflow_id=workflow_id))

    repair = AsyncMock(return_value=_mdx(SRC_ID))
    monkeypatch.setattr("app.tools.research_canvas.repair_canvas_source_via_llm", repair)
    monkeypatch.setattr(
        "app.tools.research_canvas.regenerate_canvas_mdx_via_llm",
        AsyncMock(return_value=None),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas._thread_canvas_format",
        AsyncMock(return_value="mdx"),
    )
    monkeypatch.setattr(
        "app.tools.research_canvas._thread_settings",
        AsyncMock(return_value={"llm_model": "test-model"}),
    )

    catalog = {
        SRC_ID: {
            "kind": "document",
            "file_hash": FILE_HASH,
            "label": "Doc",
        },
    }
    bad_source = _mdx("src_missing")

    context = ToolInvocationContext(thread_id=sample_thread.id, run_id=run_id)
    await invoke_research_canvas(
        ResearchCanvasRequest(
            operation="create",
            title="Repair allowlist",
            source=bad_source,
            citation_catalog=catalog,
        ),
        context,
    )
    assert repair.await_count >= 1
    allowed = repair.await_args.kwargs["allowed_cite_ids"]
    assert SRC_ID in allowed


@pytest.mark.asyncio
async def test_research_canvas_web_citation_from_run_without_manual_catalog(
    test_session_maker,
    sample_thread,
    monkeypatch,
):
    monkeypatch.setattr(
        "app.services.canvas_run_citation_catalog.async_session_maker",
        test_session_maker,
    )
    workflow_id = str(uuid.uuid4())
    run_id = str(uuid.uuid4())
    web_id = "src_web_article"
    async with test_session_maker() as session:
        async with session.begin():
            session.add(AgentWorkflow(
                id=workflow_id,
                name=workflow_id,
                framework="hermes",
                builder_id="hermes_agent",
                spec_json={},
            ))
            await session.flush()
            session.add(AgentRun(id=run_id, thread_id=sample_thread.id, workflow_id=workflow_id))
            session.add(ToolInvocation(
                id=str(uuid.uuid4()),
                run_id=run_id,
                invocation_id="web-call-1",
                tool_name="search_web",
                argument_hash="hash",
                status="completed",
                result_json={
                    "ok": True,
                    "content": "web",
                    "sources": [{"url": "https://example.com/article", "title": "Article"}],
                    "artifacts": {
                        "web_sources": [{
                            "source_id": web_id,
                            "url": "https://example.com/article",
                            "title": "Article",
                        }],
                    },
                },
            ))

    monkeypatch.setattr("app.tools.research_canvas._thread_canvas_format", AsyncMock(return_value="mdx"))
    monkeypatch.setattr("app.tools.research_canvas._thread_settings", AsyncMock(return_value={}))
    monkeypatch.setattr("app.tools.research_canvas.repair_canvas_source_via_llm", AsyncMock(return_value=None))

    created = await invoke_research_canvas(
        ResearchCanvasRequest(
            operation="create",
            title="Web canvas",
            source=_mdx(web_id),
        ),
        ToolInvocationContext(thread_id=sample_thread.id, run_id=run_id),
    )
    assert created.ok is True
    citations = ((created.artifacts or {}).get("canvas") or {}).get("spec", {}).get("citations") or []
    assert citations[0]["kind"] == "web"
    assert "example.com" in (citations[0].get("url") or "")