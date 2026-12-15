"""Ensure shared gap helpers live in runtime_protocol (rag-service image dependency)."""

from runtime_protocol.deep_research_plan import repair_plan_todo_dependencies
from runtime_protocol.read_context_pages import extract_page_ranges
from runtime_protocol.research_gaps import (
    augment_task_delivery_gaps,
    deep_research_canvas_required,
    dedupe_critic_issues,
    filter_stale_index_readiness_gaps,
)


def test_filter_stale_index_gaps_via_protocol_package():
    gaps = ["Document index is not ready for this thread."]
    filtered = filter_stale_index_readiness_gaps(
        gaps,
        manifest=[],
        evidence_texts=["Evidence (zephyr.pdf, page 1)"],
    )
    assert filtered == []


def test_dedupe_critic_issues_via_protocol_package():
    gaps = ["The document index is not ready for this thread."]
    issues = ["document index not ready", "Other"]
    assert dedupe_critic_issues(issues, gaps) == ["Other"]


def test_deep_research_always_requires_canvas():
    assert deep_research_canvas_required({"workflow_id": "deep_research_agent"})


def test_augment_adds_canvas_gap_for_deep_research_without_publish():
    gaps = augment_task_delivery_gaps(
        {"workflow_id": "deep_research_agent", "task_canvas_published": False},
        [],
    )
    assert any("research_canvas_unpublished" in gap for gap in gaps)


def test_repair_drops_unknown_dependency_todo12_todo5():
    raw = {
        "objective": "Explain pages 8-10",
        "success_criteria": ["Pages summarized"],
        "todos": [
            {
                "id": "todo-5",
                "title": "Read pages",
                "description": "Read",
                "completion_criteria": "Read",
                "dependency_ids": [],
                "profile_id": "document_researcher",
            },
            {
                "id": "todo-12",
                "title": "Synthesize",
                "description": "Write",
                "completion_criteria": "Done",
                "dependency_ids": ["todo-5", "todo-99"],
                "profile_id": "document_researcher",
            },
        ],
    }
    repaired, warnings = repair_plan_todo_dependencies(raw)
    assert warnings
    todo12 = next(item for item in repaired["todos"] if item["id"] == "todo-12")
    assert todo12["dependency_ids"] == ["todo-5"]


def test_extract_page_ranges_finds_span():
    assert extract_page_ranges("Explain pages 8-10 paragraph by paragraph") == [(8, 10)]
