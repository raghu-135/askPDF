import json
import uuid

import pytest

from app.tools.context import ToolInvocationContext
from app.tools.research_canvas import ResearchCanvasRequest, invoke_research_canvas


def _long_mdx(cite_id: str = "src_abc") -> str:
    return (
        f"# Report\n\n"
        f"Evidence synthesis with enough characters to pass validation gates in the test harness. "
        f"<Cite id=\"{cite_id}\"/>"
    )


@pytest.mark.asyncio
async def test_research_canvas_create_and_view(async_session_maker, sample_thread):
    context = ToolInvocationContext(
        thread_id=sample_thread.id,
        embedding_model=sample_thread.embedding_model,
        run_id=str(uuid.uuid4()),
    )
    catalog = {
        "src_abc": {
            "kind": "document",
            "file_hash": "a" * 32,
            "label": "Doc",
        }
    }
    created = await invoke_research_canvas(
        ResearchCanvasRequest(
            operation="create",
            title="Phase 2",
            source=_long_mdx(),
            allowed_cite_ids=["src_abc"],
            citation_catalog=catalog,
        ),
        context,
    )
    assert created.ok is True
    canvas = (created.artifacts or {}).get("canvas") or {}
    canvas_id = canvas.get("id")
    assert canvas_id

    viewed = await invoke_research_canvas(
        ResearchCanvasRequest(operation="view", canvas_id=canvas_id),
        context,
    )
    assert viewed.ok is True
    payload = json.loads(viewed.content)
    assert payload["format"] in {"mdx", "tsx"}
    assert "source" in payload