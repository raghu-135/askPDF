from app.services.canvas_v2_text import normalize_canvas_title


def test_normalize_canvas_title_decodes_html_entities():
    assert normalize_canvas_title("Ten Simple Rules &mdash; Overview") == "Ten Simple Rules — Overview"