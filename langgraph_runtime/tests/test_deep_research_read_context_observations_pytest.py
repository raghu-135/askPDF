from runtime_protocol.mcp_tool_errors import TOOL_RESULT_SIZE_EXCEEDED
from runtime_protocol.model_output_retry import is_tool_argument_validation_error
from runtime_protocol.errors import RuntimeError as AgentRuntimeError

from langgraph_runtime.workflows.deep_research_nodes import _subagent_tool_observations


def test_subagent_observations_surface_continuation_separately_from_truncated_content():
    cursor = "cont_" + ("x" * 400)
    long_body = "paragraph " * 500
    outputs = [
        {
            "content": long_body + f"\n\n[cursor={cursor}]",
            "warnings": ["tool_response_truncated"],
            "artifacts": {"continuation": cursor, "truncated": True},
            "trace": {"tool_name": "read_context"},
        }
    ]
    observations = _subagent_tool_observations(outputs)
    assert len(observations) == 1
    assert observations[0]["continuation"] == cursor
    assert observations[0]["continuation_resume"]["cursor"] == cursor
    assert "read_context" in observations[0]["continuation_hint"]
    assert len(observations[0]["content"]) <= 4_000
    assert cursor not in observations[0]["content"][-200:]


def test_tool_result_size_exceeded_counts_as_model_fixable():
    assert is_tool_argument_validation_error(
        AgentRuntimeError(TOOL_RESULT_SIZE_EXCEEDED, "segment too large", retryable=True)
    )
