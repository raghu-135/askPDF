from app.services.canvas_format_settings import default_canvas_format, normalize_canvas_format


def test_default_canvas_format_is_mdx(monkeypatch):
    monkeypatch.delenv("ASKPDF_CANVAS_FORMAT", raising=False)
    assert default_canvas_format() == "mdx"


def test_env_tsx_override(monkeypatch):
    monkeypatch.setenv("ASKPDF_CANVAS_FORMAT", "tsx")
    assert default_canvas_format() == "tsx"


def test_normalize_canvas_format():
    assert normalize_canvas_format("MDX") == "mdx"
    assert normalize_canvas_format("tsx") == "tsx"
    assert normalize_canvas_format("invalid") == default_canvas_format()