from runtime_protocol.document_visual_inspection import (
    CANVAS_EMIT_TOOL_IDS,
    DOCUMENT_INSPECTION_TOOL_IDS,
    canvas_emit_enabled,
    classify_inspect_document_result,
    document_inspection_enabled,
    format_document_visual_section,
    plan_document_visual_prefetch,
    visual_inspection_delivery_gaps,
)
from runtime_protocol.research_gaps import augment_task_delivery_gaps as augment_gaps


def test_canvas_emit_enablement_current_ids():
    for tool_id in CANVAS_EMIT_TOOL_IDS:
        assert canvas_emit_enabled([tool_id]) is True
    assert canvas_emit_enabled(["search_knowledge"]) is False


def test_document_inspection_enablement():
    for tool_id in DOCUMENT_INSPECTION_TOOL_IDS:
        assert document_inspection_enabled([tool_id]) is True


def test_classify_ready_empty_assets_is_success():
    record = classify_inspect_document_result(
        "a" * 32,
        {"ok": True, "artifacts": {"readiness": "ready", "visual_assets": [], "page_count": 2}},
    )
    assert record["status"] == "ok"
    assert visual_inspection_delivery_gaps({"records": [record]}) == []


def test_classify_failure_modes():
    missing_ok = classify_inspect_document_result("b" * 32, {"artifacts": {"visual_assets": []}})
    assert missing_ok["status"] == "failed"

    forbidden = classify_inspect_document_result(
        "c" * 32,
        {"ok": False, "error": {"code": "document_scope_forbidden"}},
    )
    assert forbidden["status"] == "forbidden"

    not_ready = classify_inspect_document_result(
        "d" * 32,
        {"ok": True, "artifacts": {"readiness": "conversion_in_progress"}},
    )
    assert not_ready["status"] == "not_ready"


def test_formatter_includes_success_assets_only():
    text = format_document_visual_section({
        "attempted": True,
        "records": [
            {
                "document_id": "e" * 32,
                "status": "ok",
                "visual_assets": [{"asset_id": "pic-1", "kind": "figure", "page": 1, "caption": ""}],
            },
            {
                "document_id": "f" * 32,
                "status": "failed",
                "message": "failed",
                "visual_assets": [],
            },
        ],
    })
    assert "pic-1" in text
    assert "f" * 32 in text  # fail-closed note


def test_augment_appends_visual_gaps():
    outcome = {
        "attempted": True,
        "records": [
            {
                "document_id": "a" * 32,
                "status": "failed",
                "code": "document_visual_prefetch_failed",
                "message": "boom",
                "visual_assets": [],
            }
        ]
    }
    gaps = augment_gaps({"document_visual_inspection": outcome}, [])
    assert any(line.startswith("document_visual_prefetch_failed:") for line in gaps)


def test_unavailable_when_inspection_disabled():
    planned, ids = plan_document_visual_prefetch(
        ["research_canvas"],
        [{"file_hash": "a" * 32}],
    )
    assert ids == []
    assert planned is not None
    assert planned["attempted"] is True
    gaps = visual_inspection_delivery_gaps(planned)
    assert gaps and gaps[0].startswith("document_visual_inspection_unavailable:")