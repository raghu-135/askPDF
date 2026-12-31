import json

import pytest

from langgraph_runtime.workflows.decision_nodes import parse_json_decision
from langgraph_runtime.workflows.runtime_invocation import safe_json_object
from runtime_protocol.task_results import RuntimeTaskResultValidationError, normalize_runtime_task_result


def test_safe_json_object_rejects_prose_wrapper():
    with pytest.raises(ValueError):
        safe_json_object('Here is JSON {"a": 1}')


def test_parse_json_decision_ignores_reasoning_channel(monkeypatch):
    from types import SimpleNamespace

    from langgraph_runtime.workflows import decision_nodes

    monkeypatch.setattr(
        decision_nodes,
        "normalize_ai_response",
        lambda _response: {"answer": "", "reasoning": '{"route":"planner"}'},
    )
    from runtime_protocol.model_output_invalid import ModelOutputInvalid

    with pytest.raises(ModelOutputInvalid):
        parse_json_decision(SimpleNamespace(content=""))


def test_normalize_runtime_task_result_rejects_aliases():
    with pytest.raises(RuntimeTaskResultValidationError):
        normalize_runtime_task_result({"status": "completed", "output": "hello"})


def test_normalize_runtime_task_result_accepts_canonical_text():
    result = normalize_runtime_task_result({"status": "completed", "text": "hello"})
    assert result.text == "hello"
