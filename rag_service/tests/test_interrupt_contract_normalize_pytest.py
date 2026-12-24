import pytest

from app.product_orchestration.interrupts import AgentRunInterruptError, normalize_pending_interrupt_payload
from runtime_protocol.delegated_child_interrupt import delegated_child_interrupt_payload
from runtime_protocol.tool_approval import ApprovalMode, ToolApprovalPolicy, tool_approval_request


def _valid_tool_request(**overrides):
    payload = tool_approval_request(
        "search_knowledge",
        {"query": "q"},
        policy=ToolApprovalPolicy(ApprovalMode.ASK),
        caller="agent",
        response_operation="run.resume",
    )
    payload.update(overrides)
    return payload


def test_normalize_rejects_missing_contract_fields():
    with pytest.raises(AgentRunInterruptError) as exc:
        normalize_pending_interrupt_payload(_valid_tool_request(type=None))
    assert exc.value.code == "interrupt_contract_invalid"


def test_normalize_rejects_illegal_type_operation_pair():
    with pytest.raises(AgentRunInterruptError) as exc:
        normalize_pending_interrupt_payload(
            _valid_tool_request(response_operation="task.plan_review.respond"),
        )
    assert exc.value.code == "interrupt_contract_invalid"


def test_delegated_child_payload_requires_child_fields():
    with pytest.raises(Exception):
        delegated_child_interrupt_payload(
            child_run_id="child",
            child_workflow_id="wf",
            pending_interrupt={"interrupt_id": "int-1"},
        )
    payload = delegated_child_interrupt_payload(
        child_run_id="child",
        child_workflow_id="wf",
        pending_interrupt=_valid_tool_request(interrupt_id="int-2"),
    )
    assert payload["type"] == "tool_approval"
    assert payload["response_operation"] == "run.resume"