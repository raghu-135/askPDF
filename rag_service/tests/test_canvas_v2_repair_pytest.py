from app.services.canvas_v2_repair import canvas_repair_model_name


def test_canvas_repair_model_name_prefers_explicit_env(monkeypatch):
    monkeypatch.setenv("ASKPDF_CANVAS_REPAIR_MODEL", "repair-model")
    assert canvas_repair_model_name("thread-model") == "repair-model"