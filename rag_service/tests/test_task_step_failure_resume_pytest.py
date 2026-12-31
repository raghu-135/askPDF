import pytest

from app.product_orchestration.enums import RESUME_ACTIONS, AgentRunResumeAction
from runtime_protocol.interrupt_contract import validate_pending_interrupt_contract


def test_task_step_failure_interrupt_contract_accepts_retry_and_cancel():
    payload = {
        "interrupt_id": "int-step-fail",
        "type": "task_step_failure",
        "kind": "pause",
        "status": "pending",
        "response_operation": "run.resume",
        "allowed_actions": ["retry", "cancel"],
        "resume_version": 1,
    }
    validated = validate_pending_interrupt_contract(payload)
    assert validated["type"] == "task_step_failure"
    assert AgentRunResumeAction.RETRY.value in RESUME_ACTIONS
    assert AgentRunResumeAction.CANCEL.value in RESUME_ACTIONS


def test_resume_actions_include_step_failure_controls():
    assert "retry" in RESUME_ACTIONS
    assert "cancel" in RESUME_ACTIONS
