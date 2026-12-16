"""Canvas API result status codes (dependency-neutral)."""

from __future__ import annotations

from typing import Any, Callable, Literal

CANVAS_RESULT_OK = "ok"
CANVAS_RESULT_INVALID = "invalid_canvas"
CANVAS_RESULT_UNSUPPORTED = "unsupported_canvas"

CanvasParseFn = Callable[[Any], Any]


def classify_canvas_parse_error(exc: Exception) -> Literal["invalid_canvas", "unsupported_canvas"]:
    message = str(exc).lower()
    if "schema_version" in message or "unsupported" in message or "unknown block" in message:
        return CANVAS_RESULT_UNSUPPORTED
    return CANVAS_RESULT_INVALID


def canvas_schema_version(raw: Any) -> int | None:
    if not isinstance(raw, dict):
        return None
    version = raw.get("schema_version")
    try:
        return int(version)
    except (TypeError, ValueError):
        return None


def load_canvas_spec_safe(
    raw: Any,
    parse_fn: CanvasParseFn,
) -> tuple[Literal["ok", "invalid_canvas", "unsupported_canvas"], dict[str, Any] | None, dict[str, Any] | None]:
    """Parse canvas JSON via caller-supplied parser; never raises."""

    try:
        spec = parse_fn(raw)
        if hasattr(spec, "model_dump"):
            return CANVAS_RESULT_OK, spec.model_dump(mode="json"), None
        if isinstance(spec, dict):
            return CANVAS_RESULT_OK, dict(spec), None
        return CANVAS_RESULT_INVALID, None, {
            "code": CANVAS_RESULT_INVALID,
            "message": "Canvas parser returned an unexpected value",
        }
    except Exception as exc:
        code = classify_canvas_parse_error(exc)
        return code, None, {"code": code, "message": str(exc)}


def load_canvas_artifact_safe(
    raw: Any,
    *,
    parse_v2_fn: CanvasParseFn,
) -> tuple[Literal["ok", "invalid_canvas", "unsupported_canvas"], dict[str, Any] | None, dict[str, Any] | None]:
    """Dispatch v2 parsing; v1 and unknown versions are unsupported (no legacy renderer)."""

    version = canvas_schema_version(raw)
    if version is None:
        return CANVAS_RESULT_INVALID, None, {
            "code": CANVAS_RESULT_INVALID,
            "message": "Canvas payload must include schema_version",
        }
    if version < 2:
        return CANVAS_RESULT_UNSUPPORTED, None, {
            "code": CANVAS_RESULT_UNSUPPORTED,
            "message": f"unsupported canvas schema_version {version}",
        }
    if version > 2:
        return CANVAS_RESULT_UNSUPPORTED, None, {
            "code": CANVAS_RESULT_UNSUPPORTED,
            "message": f"unsupported canvas schema_version {version}",
        }
    return load_canvas_spec_safe(raw, parse_v2_fn)