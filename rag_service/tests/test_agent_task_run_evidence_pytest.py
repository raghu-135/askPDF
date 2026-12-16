from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.api import agent_tasks as agent_tasks_api
from app.services.agent_task_presentation import resolve_run_evidence_manifest


def test_resolve_run_evidence_manifest_prefers_runtime_projection():
    run = SimpleNamespace(
        id="run-1",
        run_metadata_json={
            "projection": {
                "runtime_result": {
                    "task_evidence_manifest": [
                        {"id": "artifact-1", "kind": "tool_output", "sha256": "abc"},
                    ],
                    "task_incomplete_reasons": ["missing_section"],
                },
            },
        },
    )

    manifest, gaps = resolve_run_evidence_manifest(run, artifacts=[])

    assert len(manifest) == 1
    assert manifest[0]["id"] == "artifact-1"
    assert gaps == ["missing_section"]


def test_resolve_run_evidence_manifest_falls_back_to_persisted_artifacts():
    run = SimpleNamespace(id="run-1", run_metadata_json={})
    artifacts = [
        SimpleNamespace(
            id="artifact-1",
            agent_run_id="run-1",
            kind="tool_output",
            validity="valid",
            sha256="abc",
            byte_size=12,
            todo_id="todo-1",
            media_type="text/plain",
            provenance_json={"plan_revision": 1},
            source_refs_json={"tools": []},
        ),
        SimpleNamespace(
            id="artifact-2",
            agent_run_id="other-run",
            kind="tool_output",
            validity="valid",
            sha256="def",
            byte_size=8,
            todo_id=None,
            media_type="text/plain",
            provenance_json={},
            source_refs_json={},
        ),
    ]

    manifest, gaps = resolve_run_evidence_manifest(run, artifacts)

    assert len(manifest) == 1
    assert manifest[0]["id"] == "artifact-1"
    assert gaps == []


def _run_with_tool_events(tool_events: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(
        id="run-1",
        run_metadata_json={
            "projection": {
                "runtime_result": {
                    "task_evidence_manifest": [],
                    "tool_events": tool_events,
                },
            },
        },
    )


@pytest.mark.parametrize(
    ("tool_name", "result_count"),
    [
        ("get_thread_shape", 1),
        ("research_canvas", 1),
        ("search_knowledge", 0),
    ],
)
def test_resolve_run_evidence_manifest_omits_non_evidence_and_zero_result_tools(tool_name, result_count):
    run = _run_with_tool_events(
        [{"tool_name": tool_name, "tool_call_id": f"call-{tool_name}", "ok": True, "result_count": result_count}],
    )

    manifest, gaps = resolve_run_evidence_manifest(run, artifacts=[])

    assert manifest == []
    assert gaps == []


def test_resolve_run_evidence_manifest_includes_successful_retrieval_tools():
    run = _run_with_tool_events(
        [
            {"tool_name": "get_thread_shape", "tool_call_id": "call-shape", "ok": True, "result_count": 1},
            {
                "tool_name": "search_knowledge",
                "tool_call_id": "call-search",
                "ok": True,
                "result_count": 4,
                "evidence_type": "document",
            },
            {"tool_name": "search_knowledge", "tool_call_id": "call-empty", "ok": True, "result_count": 0},
        ],
    )

    manifest, gaps = resolve_run_evidence_manifest(run, artifacts=[])

    assert len(manifest) == 1
    assert manifest[0]["id"] == "call-search"
    assert manifest[0]["tool_name"] == "search_knowledge"
    assert manifest[0]["result_count"] == 4
    assert gaps == []


def test_resolve_run_evidence_manifest_falls_back_to_retrieval_sources():
    run = SimpleNamespace(
        id="run-1",
        run_metadata_json={
            "projection": {
                "runtime_result": {
                    "task_evidence_manifest": [],
                    "document_sources": [
                        {
                            "source_id": "src_doc_chunk",
                            "file_name": "sample.pdf",
                            "file_hash": "abc123",
                            "pages": [1],
                        },
                    ],
                },
            },
        },
    )

    manifest, gaps = resolve_run_evidence_manifest(run, artifacts=[])

    assert len(manifest) == 1
    assert manifest[0]["id"] == "src_doc_chunk"
    assert manifest[0]["kind"] == "retrieval_source"
    assert gaps == []


def test_resolve_run_evidence_manifest_falls_back_to_final_report_provenance():
    run = SimpleNamespace(id="run-1", run_metadata_json={})
    artifacts = [
        SimpleNamespace(
            agent_run_id="run-1",
            kind="final_report",
            validity="valid",
            provenance_json={
                "evidence_manifest": [{"id": "legacy-1", "kind": "tool_output"}],
                "evidence_gaps": ["legacy_gap"],
            },
        ),
    ]

    manifest, gaps = resolve_run_evidence_manifest(run, artifacts)

    assert manifest == [{"id": "legacy-1", "kind": "tool_output"}]
    assert gaps == ["legacy_gap"]


@pytest.mark.asyncio
async def test_run_evidence_api_returns_projection_manifest(monkeypatch):
    run = SimpleNamespace(
        id="run-1",
        task_attempt=1,
        run_metadata_json={
            "projection": {
                "runtime_result": {
                    "task_evidence_manifest": [{"id": "artifact-1", "kind": "tool_output"}],
                },
            },
        },
    )
    monkeypatch.setattr(agent_tasks_api, "_owned_task", AsyncMock())
    monkeypatch.setattr(agent_tasks_api.repository, "list_task_runs", AsyncMock(return_value=[run]))
    monkeypatch.setattr(
        agent_tasks_api.repository,
        "list_artifacts",
        AsyncMock(return_value=[]),
    )
    monkeypatch.setattr(
        agent_tasks_api.AgentWorkflowRepository,
        "list_run_events",
        AsyncMock(return_value=[]),
    )

    payload = await agent_tasks_api.get_agent_task_run_evidence("task-1", "run-1", thread_id="thread-1")

    assert payload["manifest"] == [{"id": "artifact-1", "kind": "tool_output"}]
    assert payload["evidence_gaps"] == []
