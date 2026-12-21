"""Canvas published on delegated child runs must link to the parent chat turn."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.services.agent_runtime_projection import AgentRuntimeProjection


@pytest.mark.asyncio
async def test_project_chat_result_links_child_run_canvases(monkeypatch):
    link = AsyncMock(return_value=1)
    canvas_service = SimpleNamespace(link_published_canvases_to_turn=link)
    monkeypatch.setattr(
        "app.services.canvas_service.CanvasService",
        lambda *args, **kwargs: canvas_service,
    )

    parent_run = SimpleNamespace(id="parent-run", parent_run_id=None, task_id=None, run_metadata_json={})
    child_run = SimpleNamespace(id="child-run", parent_run_id="parent-run")

    class FakeRepo:
        async def get_run(self, run_id: str):
            return parent_run if run_id == "parent-run" else child_run

        async def list_chat_turns_for_run(self, run_id: str):
            return []

        async def list_runs_for_thread(self, thread_id: str, *, limit: int = 20, status=None):
            return [parent_run, child_run]

        async def update_runtime_projection(self, *args, **kwargs):
            return None

    monkeypatch.setattr(
        "app.product_orchestration.repository.AgentWorkflowRepository",
        FakeRepo,
    )
    monkeypatch.setattr(
        "app.services.agent_runtime_projection.create_chat_turn",
        AsyncMock(return_value=SimpleNamespace(id="turn-1", completed_at=None, created_at=None)),
    )
    monkeypatch.setattr("app.services.agent_runtime_projection.increment_qa_stats", AsyncMock())
    monkeypatch.setattr(
        "app.services.agent_runtime_projection._resolve_chat_memory_embedding_model",
        AsyncMock(return_value=None),
    )

    projection = AgentRuntimeProjection()
    await projection.project_chat_result(
        thread_id="thread-1",
        question="canvas please",
        result={"status": "completed", "final_answer": "Published a research canvas.", "route": "delegate"},
        run_context={"agent_run_id": "parent-run", "agent_workflow_id": "router"},
        duration_ms=12.0,
    )

    assert link.await_count == 2
    linked_ids = [call.kwargs["agent_run_id"] for call in link.await_args_list]
    assert linked_ids == ["parent-run", "child-run"]
    assert all(call.kwargs["chat_turn_id"] == "turn-1" for call in link.await_args_list)