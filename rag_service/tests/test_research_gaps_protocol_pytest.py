from runtime_protocol.read_context_pages import extract_page_ranges
from runtime_protocol.research_gaps import augment_task_delivery_gaps, deep_research_canvas_required, gap_display_line


def test_gap_display_line_via_protocol_package():
    assert gap_display_line("  gap  ") == "gap"


def test_augment_delivery_gaps_via_protocol_package():
    gaps = augment_task_delivery_gaps({"workflow_id": "deep_research_agent"}, [])
    assert isinstance(gaps, list)


def test_extract_page_ranges_finds_span():
    assert extract_page_ranges("Explain pages 8-10 paragraph by paragraph") == [(8, 10)]


def test_deep_research_always_requires_canvas():
    assert deep_research_canvas_required({"workflow_id": "deep_research_agent"})
