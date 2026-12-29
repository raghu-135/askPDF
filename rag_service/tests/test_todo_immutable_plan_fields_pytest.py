from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.models.deep_research import DeepResearchPlanProposal
from app.services.agent_task_repository import AgentTaskConflict, _plan_todo_rows_by_id, _validate_plan_preserves_completed


def test_plan_review_rejects_evidence_expectations_drift_on_completed_todo():
    completed_db = SimpleNamespace(
        id="todo-1",
        title="Read PDF",
        description="Gather chunks",
        completion_criteria="Citations present",
        profile_id="document_researcher",
        dependency_ids_json=[],
        priority=50,
        required=True,
        status="completed",
    )
    prior_plan = {
        "todos": [{
            "id": "todo-1",
            "title": "Read PDF",
            "description": "Gather chunks",
            "completion_criteria": "Citations present",
            "dependency_ids": [],
            "priority": 50,
            "required": True,
            "profile_id": "document_researcher",
            "requires_thread_capture": False,
            "evidence_expectations": ["chunk_citations"],
        }],
    }
    mismatched = DeepResearchPlanProposal.model_validate({
        "objective": "Research",
        "success_criteria": ["Done"],
        "assumptions": [],
        "constraints": [],
        "incorporated_correction_ids": [],
        "todos": [{
            "id": "todo-1",
            "title": "Read PDF",
            "description": "Gather chunks",
            "completion_criteria": "Citations present",
            "dependency_ids": [],
            "priority": 50,
            "required": True,
            "profile_id": "document_researcher",
            "evidence_expectations": [],
            "requires_thread_capture": False,
        }],
    })
    prior_rows = _plan_todo_rows_by_id(prior_plan)
    with pytest.raises(AgentTaskConflict):
        _validate_plan_preserves_completed([completed_db], mismatched, prior_plan_todos=prior_rows)