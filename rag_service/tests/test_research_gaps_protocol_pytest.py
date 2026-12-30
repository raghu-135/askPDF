from runtime_protocol.research_gaps import augment_task_delivery_gaps, gap_display_line


def test_gap_display_line_via_protocol_package():
    assert gap_display_line("  gap  ") == "gap"


def test_augment_delivery_gaps_via_protocol_package():
    gaps = augment_task_delivery_gaps({"workflow_id": "deep_research_agent"}, [])
    assert isinstance(gaps, list)