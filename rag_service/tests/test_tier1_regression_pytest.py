from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.services.agent_runtime_projection import AgentRuntimeProjection
from app.services.agent_task_presentation import resolve_run_evidence_manifest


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
    manifest, _ = resolve_run_evidence_manifest(run, artifacts=[])
    assert manifest == []