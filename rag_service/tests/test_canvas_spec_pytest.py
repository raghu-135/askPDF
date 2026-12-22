import pytest

from app.models.canvas_v2 import CANVAS_V2_SPEC_VERSION, CanvasSpecV2, parse_canvas_v2_spec


def test_parse_canvas_v2_spec_accepts_mdx():
    raw = {
        "schema_version": 2,
        "format": "mdx",
        "title": "Report",
        "source": "# Title\n\nBody with enough content for validation.",
        "compiled_script": "/* compiled */",
        "citations": [],
    }
    spec = parse_canvas_v2_spec(raw)
    assert spec.schema_version == CANVAS_V2_SPEC_VERSION
    assert spec.format == "mdx"


def test_parse_canvas_v2_spec_rejects_version_one():
    with pytest.raises(ValueError, match="unsupported canvas schema_version 1"):
        parse_canvas_v2_spec({
            "schema_version": 1,
            "format": "mdx",
            "title": "Legacy",
            "source": "# Legacy",
            "compiled_script": "/* compiled */",
        })


def test_canvas_spec_v2_model_forbids_extra_fields():
    with pytest.raises(Exception):
        CanvasSpecV2.model_validate({
            "schema_version": 2,
            "format": "mdx",
            "title": "Report",
            "source": "# Report",
            "compiled_script": "/* compiled */",
            "unexpected": True,
        })