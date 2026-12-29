from pydantic import ValidationError

from runtime_protocol.errors import RuntimeError, sanitized_exception_details


def test_sanitized_exception_details_truncates_message():
    details = sanitized_exception_details(ValueError("x" * 600), node_id="deep_task_planner")
    assert details["exception_type"] == "ValueError"
    assert len(details["message"]) <= 500
    assert details["node_id"] == "deep_task_planner"


def test_runtime_error_from_exception_merges_sanitized_fields():
    from pydantic import BaseModel

    class _Sample(BaseModel):
        count: int

    try:
        _Sample.model_validate({"count": "nope"})
    except ValidationError as exc:
        caught = exc
    else:
        raise AssertionError("expected validation error")
    error = RuntimeError.from_exception(
        caught,
        code="runtime_execution_failed",
        safe_message="Agent runtime execution failed",
        operation_id="op-1",
    )
    payload = error.to_dict()
    assert payload["details"]["exception_type"] == "ValidationError"
    assert "validation error" in payload["details"]["message"].lower()
    assert payload["details"]["operation_id"] == "op-1"