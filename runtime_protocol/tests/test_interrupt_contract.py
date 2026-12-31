import pytest

from runtime_protocol.interrupt_contract import (
    InterruptContractError,
    delegated_child_requires_fields,
    validate_interrupt_type_and_operation,
    validate_pending_interrupt_contract,
)

LEGAL_PAIRS = [
    ("tool_approval", "run.resume"),
    ("tool_approval", "run.approval.respond"),
    ("task_pause", "run.resume"),
    ("task_step_failure", "run.resume"),
    ("plan_review", "task.plan_review.respond"),
    ("budget_review", "task.budget_review.respond"),
    ("incomplete_result_review", "task.result_review.respond"),
    ("human_review", "run.resume"),
    ("option_review", "run.resume"),
    ("final_answer_review", "run.resume"),
    ("plan_approval", "run.resume"),
]


@pytest.mark.parametrize("interrupt_type,response_operation", LEGAL_PAIRS)
def test_legal_type_operation_pairs(interrupt_type, response_operation):
    validate_interrupt_type_and_operation(interrupt_type, response_operation)


@pytest.mark.parametrize(
    "interrupt_type,response_operation",
    [
        ("tool_approval", "task.plan_review.respond"),
        ("task_pause", "run.approval.respond"),
        ("plan_review", "run.resume"),
        ("budget_review", "task.result_review.respond"),
        ("unknown_gate", "task.budget_review.respond"),
        ("unknown_gate", "run.resume"),
        ("hermes_approval", "run.approval.respond"),
    ],
)
def test_illegal_type_operation_pairs(interrupt_type, response_operation):
    with pytest.raises(InterruptContractError) as exc:
        validate_interrupt_type_and_operation(interrupt_type, response_operation)
    assert exc.value.code == "interrupt_contract_invalid"


def test_validate_pending_interrupt_requires_core_fields():
    with pytest.raises(InterruptContractError) as exc:
        validate_pending_interrupt_contract({})
    assert exc.value.code == "interrupt_contract_invalid"

    payload = {
        "interrupt_id": "int-1",
        "type": "tool_approval",
        "kind": "approval",
        "status": "pending",
        "response_operation": "run.resume",
        "allowed_actions": ["approve"],
        "resume_version": 1,
    }
    validated = validate_pending_interrupt_contract(payload)
    assert validated["resume_version"] == 1
    assert validated["status"] == "pending"


def test_validate_pending_interrupt_rejects_missing_status():
    with pytest.raises(InterruptContractError) as exc:
        validate_pending_interrupt_contract({
            "interrupt_id": "int-1",
            "type": "tool_approval",
            "kind": "approval",
            "response_operation": "run.resume",
            "allowed_actions": ["approve"],
            "resume_version": 1,
        })
    assert exc.value.code == "interrupt_contract_invalid"


def test_delegated_child_missing_fields_fail_closed():
    with pytest.raises(InterruptContractError):
        delegated_child_requires_fields({"interrupt_id": "x"})
    delegated_child_requires_fields(
        {"type": "tool_approval", "response_operation": "run.resume"},
    )
