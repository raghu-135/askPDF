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
    assert is_tool_argument_validation_error(ValueError("bad")) is True
    assert is_tool_argument_validation_error(
        AgentRuntimeError("browser_invalid_url", "nope", retryable=False)
    ) is True
    assert is_tool_argument_validation_error(
        AgentRuntimeError("mcp_unavailable", "down", retryable=True)
    ) is False
