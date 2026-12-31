from runtime_protocol.mcp_tool_errors import TOOL_ARGUMENTS_INVALID, TOOL_RESULT_SIZE_EXCEEDED
from runtime_protocol.model_output_retry import (
    format_validation_feedback,
    is_tool_argument_validation_error,
    model_output_max_retries,
)
from runtime_protocol.errors import RuntimeError as AgentRuntimeError


def test_model_output_max_retries_default(monkeypatch):
    monkeypatch.delenv("MODEL_OUTPUT_MAX_RETRIES", raising=False)
    assert model_output_max_retries() == 2


def test_format_validation_feedback():
    text = format_validation_feedback(["missing field", "bad type"])
    assert "missing field" in text
    assert text.startswith("Validation failed")


def test_tool_argument_validation_classification():
    from pydantic import ValidationError

    from runtime_protocol.model_output_invalid import ModelOutputInvalid
    from runtime_protocol.model_output_retry import is_model_output_validation_error

    assert is_tool_argument_validation_error(ValidationError.from_exception_data("x", [])) is False
    assert is_tool_argument_validation_error(ValueError("bad")) is False
    assert is_model_output_validation_error(ModelOutputInvalid("bad")) is True
    assert is_model_output_validation_error(ValueError("bad")) is False
    assert is_tool_argument_validation_error(
        AgentRuntimeError("browser_invalid_url", "nope", retryable=False)
    ) is False
    assert is_tool_argument_validation_error(
        AgentRuntimeError(TOOL_ARGUMENTS_INVALID, "nope", retryable=True)
    ) is True
    assert is_tool_argument_validation_error(
        AgentRuntimeError(TOOL_RESULT_SIZE_EXCEEDED, "too large", retryable=True)
    ) is True
    assert is_tool_argument_validation_error(
        AgentRuntimeError("invalid_tool_arguments", "nope", retryable=True)
    ) is False
    assert is_tool_argument_validation_error(
        AgentRuntimeError("mcp_unavailable", "down", retryable=True)
    ) is False
