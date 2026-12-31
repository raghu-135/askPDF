from runtime_protocol.research_gaps import (
    augment_task_delivery_gaps,
    canvas_gap_blocks_result_acceptance,
    canvas_publish_outcome,
    gap_display_line,
    reconcile_research_canvas_delivery_gates,
    research_canvas_published_for_delivery,
)
from runtime_protocol.task_results import normalize_runtime_task_result


def test_gap_display_line_from_mapping():
    assert gap_display_line({"message": " Need pages "}) == "Need pages"


def test_reconcile_canvas_gates_when_published():
    gaps, warnings = reconcile_research_canvas_delivery_gates(
        ["research_canvas_unpublished: missing"],
        [{"code": "research_canvas_publish_failed", "message": "x"}],
        delivery_context={"task_canvas_published": True},
    )
    assert gaps == []
    assert warnings == []


def test_augment_task_delivery_gaps_adds_unpublished_when_required():
    result = {
        "workflow_id": "deep_research_agent",
        "task_canvas_publish_required": True,
        "task_result_warnings": [],
    }
    gaps = augment_task_delivery_gaps(result, ["model_gap"])
    assert "model_gap" in gaps
    assert any("research_canvas_unpublished" in gap for gap in gaps)


def test_canvas_gap_blocks_acceptance_when_unpublished():
    blocked = canvas_gap_blocks_result_acceptance(
        ["research_canvas_unpublished: required"],
        [],
        delivery_context={"task_canvas_published": False},
    )
    assert blocked is True
    assert research_canvas_published_for_delivery({"task_canvas_published": True}) is True


def test_canvas_publish_outcome_reads_state_flags():
    assert canvas_publish_outcome({"task_canvas_published": True}) == "published"
    assert canvas_publish_outcome({"task_canvas_publish_failed": {"code": "x"}}) == "failed"
    assert canvas_publish_outcome({}) == "not_attempted"


def test_normalize_runtime_task_result_structured_gaps():
    result = normalize_runtime_task_result({
        "status": "completed_with_warnings",
        "text": "Partial answer",
        "gaps": [{"code": "MISSING_SALES_FIGURES", "message": "Sales figures were not found."}],
    })
    assert result.gaps == ("Sales figures were not found.",)
