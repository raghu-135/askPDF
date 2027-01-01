from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_retry import MODEL_OUTPUT_RETRIES_EXHAUSTED
from langgraph_runtime.mcp_client import MCPUnavailableError


def test_runtime_execution_error_projects_safe_message():
    exc = AgentRuntimeError(
        MODEL_OUTPUT_RETRIES_EXHAUSTED,
        "The answer synthesizer returned no user-facing content.",
        retryable=False,
    )
    from runtime_protocol.model_errors import user_facing_model_error

    payload = user_facing_model_error(str(exc), exc=exc)
    assert payload["code"] == MODEL_OUTPUT_RETRIES_EXHAUSTED
    assert "no user-facing content" in payload["safe_message"]


def test_mcp_unavailable_projects_raw_protocol_message():
    exc = MCPUnavailableError("read_context", cause=ConnectionError("reset"), category="connection", retryable=True)
    data = exc.as_dict()
    assert data["code"] == "mcp_unavailable"
    assert "reset" in data["raw_message"]
