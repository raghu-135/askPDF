from app.services.document_conversion_service import (
    _align_sentences_to_cells,
    _apply_page_dimensions_to_sentences,
    _bbox_within_page,
    _bboxes_from_element_provenance,
)
from app.services.parsing_service import DoclingParseResult


def test_provenance_bboxes_include_page_dimensions_and_stay_inside_page():
    page_dimensions = {1: (612.0, 792.0)}
    element = {
        "element_id": "el-1",
        "provenance": [
            {
                "page_no": 1,
                "bbox": {"l": 72.0, "t": 700.0, "r": 300.0, "b": 680.0},
            }
        ],
    }
    bboxes = _bboxes_from_element_provenance(element, page_dimensions=page_dimensions)
    assert len(bboxes) == 1
    box = bboxes[0]
    assert box["page_width"] == 612.0
    assert box["page_height"] == 792.0
    assert _bbox_within_page(box, box["page_width"], box["page_height"])


def test_provenance_bboxes_honor_topleft_coord_origin():
    page_dimensions = {1: (400.0, 300.0)}
    element = {
        "element_id": "pic-1",
        "provenance": [
            {
                "page_no": 1,
                "bbox": {"l": 40.0, "t": 40.0, "r": 160.0, "b": 120.0, "coord_origin": "TOPLEFT"},
            }
        ],
    }
    bboxes = _bboxes_from_element_provenance(element, page_dimensions=page_dimensions)
    assert len(bboxes) == 1
    box = bboxes[0]
    assert box["y0"] == 40.0
    assert box["y1"] == 120.0


def test_apply_page_dimensions_stamps_aligned_sentence_boxes():
    page_dimensions = {1: (400.0, 600.0)}
    sentences = [
        {
            "page": 1,
            "bboxes": [{"page": 1, "x0": 10, "y0": 20, "x1": 90, "y1": 40}],
            "bbox": {"page": 1, "x0": 10, "y0": 20, "x1": 90, "y1": 40},
        }
    ]
    _apply_page_dimensions_to_sentences(sentences, page_dimensions)
    box = sentences[0]["bboxes"][0]
    assert box["page_width"] == 400.0
    assert box["page_height"] == 600.0
    assert sentences[0]["page_width"] == 400.0
    assert sentences[0]["page_height"] == 600.0


def test_align_sentences_to_cells_stamps_page_sizes_on_provenance_fallback():
    page_dimensions = {1: (612.0, 792.0)}
    element = {
        "element_id": "el-1",
        "element_type": "text",
        "text": "OCR-only sentence with no word cells.",
        "provenance": [
            {
                "page_no": 1,
                "bbox": {"l": 72.0, "t": 700.0, "r": 300.0, "b": 680.0},
            }
        ],
        "raw": {},
    }
    canonical = [
        {
            "element_type": "text",
            "text": "OCR-only sentence with no word cells.",
            "pages": [1],
            "source_element_ids": ["el-1"],
            "source_spans": [{"start": 0, "end": len("OCR-only sentence with no word cells.")}],
            "bboxes": [],
        }
    ]
    parse_result = DoclingParseResult(document=None, page_sizes=page_dimensions, word_cells_by_page={})
    aligned = _align_sentences_to_cells(
        canonical,
        parse_result,
        elements_by_id={"el-1": element},
        docling_json={},
    )
    box = aligned[0]["bboxes"][0]
    assert box["page_width"] > 0
    assert box["page_height"] > 0
    assert _bbox_within_page(box, box["page_width"], box["page_height"])
