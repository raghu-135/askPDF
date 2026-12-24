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


def test_normalize_rejects_missing_status():
    with pytest.raises(AgentRunInterruptError) as exc:
        normalize_pending_interrupt_payload(_valid_tool_request(status=None))
    assert exc.value.code == "interrupt_contract_invalid"


def test_plan_review_rewrite_rejects_missing_resume_version():
    from app.product_orchestration.interrupts import rewrite_runtime_plan_review_interrupt, AgentRunInterruptError

    with pytest.raises(AgentRunInterruptError) as exc:
        rewrite_runtime_plan_review_interrupt(
            {
                "type": "plan_review",
                "status": "pending",
                "allowed_actions": ["accept"],
            },
            plan_revision=1,
            content_hash="abc",
            todo_count=1,
            reason="initial",
        )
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