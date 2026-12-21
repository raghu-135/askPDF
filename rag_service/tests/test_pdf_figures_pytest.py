import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fitz
import pytest

from app.services.document_pipeline import build_canonical_payload, derive_hierarchy, project_sentences
from app.services.document_visual_assets import collect_visual_assets, parse_normalized_region
from app.services.pdf_render_service import clamp_render_dpi, clamp_render_pad, render_pdf_region_png
from app.tools.contracts import InspectDocumentRequest
from app.agent.tool_contract import normalize_tool_result
from app.tools.retrieval_knowledge import inspect_document


def _minimal_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.draw_rect(fitz.Rect(40, 40, 160, 120), color=(1, 0, 0), fill=(1, 0.8, 0.8))
    data = doc.tobytes()
    doc.close()
    return data


def test_picture_elements_persist_with_caption_and_skip_retrieval_sentences():
    docling_export = {
        "pages": [{"size": {"width": 400.0, "height": 300.0}}],
        "texts": [
            {
                "self_ref": "#/texts/0",
                "label": "caption",
                "text": "Figure 1: Revenue trend",
                "prov": [],
            }
        ],
        "pictures": [
            {
                "self_ref": "#/pictures/0",
                "label": "picture",
                "captions": [{"$ref": "#/texts/0"}],
                "prov": [
                    {
                        "page_no": 1,
                        "bbox": {"l": 40, "t": 260, "r": 160, "b": 180, "coord_origin": "BOTTOMLEFT"},
                    }
                ],
            }
        ],
        "body": {"children": [{"$ref": "#/pictures/0"}]},
    }

    class FakeDocument:
        def export_to_dict(self):
            return docling_export

    payload = build_canonical_payload(FakeDocument(), filename="fig.pdf", document_identity="fig-file")
    assert len(payload["elements"]) == 1
    picture = payload["elements"][0]
    assert picture["element_type"] == "picture"
    assert picture["text"] == "Figure 1: Revenue trend"
    assert picture["pages"] == [1]

    sections, elements = derive_hierarchy(payload)
    assert sections == []
    assert len(elements) == 1
    sentences = project_sentences({"elements": elements})
    assert sentences == []


@pytest.mark.asyncio
async def test_inspect_document_returns_visual_assets_and_page_count(monkeypatch):
    repo = SimpleNamespace(
        get_sections=AsyncMock(return_value=[]),
        get_elements=AsyncMock(
            return_value=[
                SimpleNamespace(
                    element_id="pic-1",
                    element_type="picture",
                    label="picture",
                    text="Figure caption",
                    section_id=None,
                    page_start=1,
                    page_end=1,
                    provenance_json={"items": [{"page_no": 1, "bbox": {"l": 40, "t": 260, "r": 160, "b": 180, "coord_origin": "BOTTOMLEFT"}}]},
                    structure_json={"raw": {}},
                )
            ]
        ),
        get_descendant_section_ids=AsyncMock(return_value=[]),
        get=AsyncMock(
            return_value=SimpleNamespace(
                document_json={
                    "docling": {"pages": [{"size": {"width": 400.0, "height": 300.0}}]},
                }
            )
        ),
    )
    monkeypatch.setattr("app.tools.retrieval_knowledge.get_canonical_document_repo", lambda: repo)
    monkeypatch.setattr(
        "app.services.document_projection_service.evaluate_document_freshness",
        AsyncMock(
            return_value={
                "canonical_ready": True,
                "canonical": SimpleNamespace(generation="generation-1", status="completed"),
            }
        ),
    )

    class Services:
        async def document_lookup(self, _thread_id):
            return {"file-1": {"file_name": "paper.pdf"}}

    raw = await inspect_document(
        InspectDocumentRequest(document_id="file-1"),
        SimpleNamespace(thread_id="thread-1", embedding_model="text-embedding-test"),
        services=Services(),
    )
    normalized = normalize_tool_result(raw.to_json(), tool_name="inspect_document")
    payload = json.loads(normalized["content"])
    assert payload["page_count"] == 1
    assert payload["visual_assets"][0]["kind"] == "figure"
    assert payload["visual_assets"][0]["asset_id"] == "pic-1"
    assert payload["outline"] == []
    assert normalized["artifacts"]["visual_assets"][0]["caption"] == "Figure caption"


def test_render_pdf_region_png_scales_down_and_crops():
    pdf_bytes = _minimal_pdf_bytes()
    png, width, height = render_pdf_region_png(
        pdf_bytes,
        page_number=1,
        region=(0.1, 0.1, 0.5, 0.5),
        dpi=200,
    )
    assert png.startswith(b"\x89PNG")
    assert max(width, height) <= 2048


def test_parse_normalized_region_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        parse_normalized_region("0,0,2,0.5")
    assert clamp_render_dpi(500) == 200
    assert clamp_render_pad(None) == 0.025


def test_collect_visual_assets_table_kind():
    assets = collect_visual_assets(
        [
            {
                "element_id": "table-1",
                "element_type": "table",
                "text": "Summary table",
                "pages": [2],
                "provenance": [
                    {
                        "page_no": 2,
                        "bbox": {"l": 10, "t": 500, "r": 200, "b": 300, "coord_origin": "BOTTOMLEFT"},
                    }
                ],
            }
        ],
        docling_json={"pages": [{"size": {"width": 612.0, "height": 792.0}}, {"size": {"width": 612.0, "height": 792.0}}]},
    )
    assert assets[0]["kind"] == "table"
    assert assets[0]["page"] == 2
    assert assets[0]["bbox"][0] < assets[0]["bbox"][2]


def test_visual_asset_bbox_honors_topleft_coord_origin():
    assets = collect_visual_assets(
        [
            {
                "element_id": "pic-topleft",
                "element_type": "picture",
                "text": "Top-left figure",
                "pages": [1],
                "provenance": [
                    {
                        "page_no": 1,
                        "bbox": {"l": 40, "t": 40, "r": 160, "b": 120, "coord_origin": "TOPLEFT"},
                    }
                ],
            }
        ],
        docling_json={"pages": [{"size": {"width": 400.0, "height": 300.0}}]},
    )
    bbox = assets[0]["bbox"]
    assert bbox[1] == pytest.approx(40 / 300)
    assert bbox[3] == pytest.approx(120 / 300)
    assert bbox[1] < bbox[3]