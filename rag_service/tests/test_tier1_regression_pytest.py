from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.services.agent_runtime_projection import AgentRuntimeProjection
from app.services.agent_task_presentation import resolve_run_evidence_manifest
from runtime_protocol.evidence_manifest import manifest_citation_id_set
from runtime_protocol.research_gaps import canvas_draft_grounded_in_manifest


@pytest.mark.asyncio
async def test_project_chat_result_empty_completed_answer_becomes_failed():
    projection = AgentRuntimeProjection()
    with (
        patch(
            "app.services.agent_runtime_projection.create_chat_turn",
            new=AsyncMock(return_value=SimpleNamespace(id="turn-1")),
        ),
        patch(
            "app.services.agent_runtime_projection._resolve_chat_memory_embedding_model",
            new=AsyncMock(return_value=None),
        ),
    ):
        result = await projection.project_chat_result(
            thread_id="thread-1",
            question="Hi",
            result={"status": "completed", "final_answer": ""},
            run_context={"agent_run_id": None},
        )
    assert result.get("agent_error", {}).get("code") == "answer_empty"


def test_resolve_run_evidence_manifest_no_telemetry_fallback():
    run = SimpleNamespace(
        id="run-1",
        run_metadata_json={"projection": {"runtime_result": {"task_evidence_manifest": []}}},
    )
    manifest, _ = resolve_run_evidence_manifest(run)
    assert manifest == []


def test_product_todo_model_rejects_requires_thread_capture_on_non_browser():
    from pydantic import ValidationError

    from app.models.deep_research import DeepResearchTodoProposal, SubagentProfileId

    try:
        DeepResearchTodoProposal(
            id="todo-1",
            title="Doc",
            description="d",
            completion_criteria="c",
            dependency_ids=[],
            priority=50,
            required=True,
            evidence_expectations=[],
            profile_id=SubagentProfileId.DOCUMENT,
            requires_thread_capture=True,
        )
        raised = False
    except ValidationError:
        raised = True
    assert raised


def test_product_manifest_reload_preserves_source_refs_for_grounding():
    """Simulate task runtime manifest rows after DB reload (source_refs_json preserved)."""

    file_hash = "b" * 32
    manifest = [
        {
            "id": "art-1",
            "kind": "tool_output",
            "sha256": "deadbeef",
            "byte_size": 10,
            "source_refs": {
                "sources": [{"source_id": f"src_{file_hash}", "file_hash": file_hash, "chunk_id": "c-7"}],
            },
        },
    ]
    src_cite = f"src_{file_hash}"
    assert src_cite in manifest_citation_id_set(manifest)
    draft = {"operation": "create", "title": "R", "source": f'<Cite id="{src_cite}"/>'}
    assert canvas_draft_grounded_in_manifest(draft, manifest) is True


@pytest.mark.asyncio
async def test_project_chat_result_existing_turn_empty_answer_becomes_failed():
    projection = AgentRuntimeProjection()
    existing = SimpleNamespace(
        id="turn-existing",
        payload={"answer": "old"},
        agent_run_turn_kind="assistant_final",
        agent_run_sequence=0,
        completed_at=None,
        created_at=None,
    )
    with (
        patch("app.services.agent_runtime_projection.create_chat_turn", new=AsyncMock()),
        patch(
            "app.services.agent_runtime_projection.update_chat_turn_result",
            new=AsyncMock(return_value=existing),
        ) as update_turn,
        patch(
            "app.services.agent_runtime_projection._resolve_chat_memory_embedding_model",
            new=AsyncMock(return_value=None),
        ),
        patch("app.product_orchestration.repository.AgentWorkflowRepository") as repo_cls,
    ):
        repo = repo_cls.return_value
        repo.get_run = AsyncMock(return_value=SimpleNamespace(run_metadata_json={}, task_id=None, parent_run_id=None))
        repo.list_chat_turns_for_run = AsyncMock(return_value=[existing])
        repo.list_runs_for_thread = AsyncMock(return_value=[])
        repo.update_runtime_projection = AsyncMock()
        await projection.project_chat_result(
            thread_id="thread-1",
            question="Hi",
            result={"status": "completed", "final_answer": ""},
            run_context={"agent_run_id": "run-1"},
        )
    update_turn.assert_awaited_once()
    assert update_turn.await_args.kwargs["status"] == "failed"


@pytest.mark.asyncio
async def test_project_chat_result_empty_completed_sets_run_status_failed():
    projection = AgentRuntimeProjection()
    with (
        patch(
            "app.services.agent_runtime_projection.create_chat_turn",
            new=AsyncMock(return_value=SimpleNamespace(id="turn-1")),
        ) as create_turn,
        patch(
            "app.services.agent_runtime_projection._resolve_chat_memory_embedding_model",
            new=AsyncMock(return_value=None),
        ),
    ):
        result = await projection.project_chat_result(
            thread_id="thread-1",
            question="Hi",
            result={"status": "completed", "final_answer": ""},
            run_context={"agent_run_id": None},
        )
    assert result.get("status") == "failed"
    assert create_turn.await_args.kwargs["status"] == "failed"
