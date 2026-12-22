import pytest

from app.services.canvas_service import CanvasValidationError, validate_canvas_payload


def test_validate_canvas_payload_rejects_schema_version_one():
    with pytest.raises(CanvasValidationError, match="schema_version 2"):
        validate_canvas_payload({
            "spec": {
                "schema_version": 1,
                "title": "Legacy",
                "sections": [],
            }
        })


def test_validate_canvas_payload_rejects_missing_schema_version():
    with pytest.raises(CanvasValidationError, match="schema_version 2"):
        validate_canvas_payload({
            "spec": {
                "format": "mdx",
                "title": "Missing version",
                "source": "# Missing",
                "compiled_script": "/* x */",
            }
        })


@pytest.mark.asyncio
async def test_load_quoted_canvas_revisions_skips_unsupported(monkeypatch):
    from app.services.canvas_service import load_quoted_canvas_revisions

    async def fake_get(thread_id, canvas_id, *, resolve_current=True):
        return {
            "id": canvas_id,
            "status": "unsupported_canvas",
            "spec": None,
            "title": "Legacy",
        }

    class FakeService:
        async def get(self, thread_id, canvas_id, *, resolve_current=True):
            return await fake_get(thread_id, canvas_id, resolve_current=resolve_current)

    monkeypatch.setattr("app.services.canvas_service.CanvasService", FakeService)
    canvas_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    revisions = await load_quoted_canvas_revisions("thread-1", f"Revise canvas {canvas_id} please.")
    assert revisions == []


def test_validate_canvas_payload_rejects_unknown_schema_version():
    with pytest.raises(CanvasValidationError, match="schema_version 2"):
        validate_canvas_payload({
            "spec": {
                "schema_version": 3,
                "format": "mdx",
                "title": "Bad",
                "source": "# Bad with enough characters for schema parsing.",
                "compiled_script": "/* x */",
            }
        })