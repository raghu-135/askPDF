from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from langgraph_runtime.models.deep_research import DeepResearchPlanProposal
from langgraph_runtime.workflows import deep_research_nodes


def _valid_plan_json() -> str:
    payload = {
        "objective": "Compare industry benchmarks using live web search",
        "success_criteria": ["Cite PDF and web benchmarks"],
        "assumptions": [],
        "constraints": [],
        "incorporated_correction_ids": [],
        "todos": [
            {
                "id": "todo-1",
                "title": "Review attached PDFs",
                "description": "Gather document evidence from uploads.",
                "completion_criteria": "Relevant passages identified",
                "dependency_ids": [],
                "priority": 50,
                "required": True,
                "profile_id": "document_researcher",
                "evidence_expectations": [],
            },
        ],
    }
    DeepResearchPlanProposal.model_validate(payload)
    return json.dumps(payload)


@pytest.mark.asyncio
async def test_deep_task_planner_returns_web_evidence_gaps_without_name_error(monkeypatch):
    """Regression: planner must bind web_search_mode before _web_evidence_plan_gaps."""
    plan_json = _valid_plan_json()
    persisted_todo = SimpleNamespace(
        id="todo-1",
        title="Review attached PDFs",
        description="Gather document evidence from uploads.",
        completion_criteria="Relevant passages identified",
        dependency_ids_json=[],
        priority=50,
        required=True,
        profile_id="document_researcher",
        status="pending",
        attempt=1,
        max_attempts=2,
        progress=0,
        result_summary=None,
        artifact_ids_json=[],
        version=1,
    )
    services = SimpleNamespace(
        pending_course_corrections=AsyncMock(return_value=[]),
        resolve_memory=AsyncMock(return_value={"memories": [], "excluded_memory_ids": []}),
        persist_plan=AsyncMock(
            return_value=(SimpleNamespace(revision=1), [persisted_todo]),
        ),
        mark_course_corrections_applied=AsyncMock(return_value=None),
        events=None,
    )
    monkeypatch.setattr(deep_research_nodes, "services_from_config", lambda *_args, **_kwargs: services)
    monkeypatch.setattr(
        deep_research_nodes,
        "_call_model",
        AsyncMock(return_value=(plan_json, {})),
    )
    monkeypatch.setattr(deep_research_nodes, "_emit_planner_validation", AsyncMock(return_value=None))

    state = {
        "agent_task_id": "task-planner-gaps",
        "thread_id": "thread-1",
        "question": "Compare industry benchmarks using live web search",
        "web_search_mode": "off",
        "browser_access_mode": "off",
        "task_enabled_profiles": ["document_researcher", "web_researcher"],
        "task_limits": {"max_todos": 10},
        "task_todos": [],
        "task_version": 1,
        "task_run_plan_count": 0,
        "task_observed_plan_revision": 0,
        "task_plan_changes": [],
        "context_window": 128_000,
    }

    update = await deep_research_nodes.deep_task_planner(state, {"configurable": {}})

    assert "task_result_gaps" in update
    gaps = update["task_result_gaps"]
    assert gaps
    assert any("web search is off" in str(line).casefold() for line in gaps)
    assert update["task_plan_revision"] == 1
    assert update["task_todos"]