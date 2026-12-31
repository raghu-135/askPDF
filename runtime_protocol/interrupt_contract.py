"""Shared pending-interrupt taxonomy for runtimes, product API, and UI."""

from __future__ import annotations

from typing import Any, FrozenSet, Mapping, Sequence

INTERRUPT_KINDS = frozenset({"approval", "interrupt", "pause"})

PENDING_INTERRUPT_RESPONSE_OPERATIONS = frozenset({
    "run.resume",
    "run.approval.respond",
    "task.result_review.respond",
    "task.budget_review.respond",
    "task.plan_review.respond",
})

PRODUCT_TASK_INTERRUPT_TYPES = frozenset({
    "task_pause",
    "task_step_failure",
    "plan_review",
    "budget_review",
    "incomplete_result_review",
})

TOOL_APPROVAL_INTERRUPT_TYPE = "tool_approval"

LANGGRAPH_HITL_INTERRUPT_TYPES = frozenset({
    "human_review",
    "option_review",
    "final_answer_review",
    "hitl_gate",
    "approval",
    "plan_approval",
})

PENDING_INTERRUPT_STATUSES = frozenset({
    "pending",
    "resumed",
    "rejected",
    "expired",
})

TOOL_APPROVAL_RESPONSE_OPERATIONS = frozenset({
    "run.resume",
    "run.approval.respond",
})

TYPE_TO_RESPONSE_OPERATIONS: dict[str, frozenset[str]] = {
    TOOL_APPROVAL_INTERRUPT_TYPE: TOOL_APPROVAL_RESPONSE_OPERATIONS,
    "task_pause": frozenset({"run.resume"}),
    "task_step_failure": frozenset({"run.resume"}),
    "plan_review": frozenset({"task.plan_review.respond"}),
    "budget_review": frozenset({"task.budget_review.respond"}),
    "incomplete_result_review": frozenset({"task.result_review.respond"}),
    **{hitl_type: frozenset({"run.resume"}) for hitl_type in LANGGRAPH_HITL_INTERRUPT_TYPES},
}

LEGAL_INTERRUPT_TYPES = frozenset(TYPE_TO_RESPONSE_OPERATIONS)


class InterruptContractError(ValueError):
  """Raised when a pending-interrupt payload violates the shared contract."""

  def __init__(self, code: str, message: str):
    super().__init__(message)
    self.code = code
    self.message = message


def allowed_response_operations(interrupt_type: str) -> frozenset[str]:
    if interrupt_type not in TYPE_TO_RESPONSE_OPERATIONS:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            f"Interrupt type {interrupt_type!r} is not in the closed interrupt taxonomy.",
        )
    return TYPE_TO_RESPONSE_OPERATIONS[interrupt_type]


def validate_interrupt_kind(kind: Any) -> str:
    normalized = str(kind or "").strip()
    if normalized not in INTERRUPT_KINDS:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            "The pending interrupt must declare kind as approval, interrupt, or pause.",
        )
    return normalized


def validate_interrupt_status(status: Any) -> str:
    normalized = str(status or "").strip()
    if normalized not in PENDING_INTERRUPT_STATUSES:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            "The pending interrupt must declare a valid status.",
        )
    return normalized


def validate_interrupt_type_and_operation(interrupt_type: str, response_operation: str) -> None:
    if not interrupt_type:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            "The pending interrupt must declare a type.",
        )
    if interrupt_type not in LEGAL_INTERRUPT_TYPES:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            f"Interrupt type {interrupt_type!r} is not in the closed interrupt taxonomy.",
        )
    if response_operation not in PENDING_INTERRUPT_RESPONSE_OPERATIONS:
        raise InterruptContractError(
            "interrupt_response_operation_invalid",
            "The pending interrupt must declare a supported response operation.",
        )
    legal = allowed_response_operations(interrupt_type)
    if response_operation not in legal:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            f"Interrupt type {interrupt_type!r} cannot be resumed with {response_operation!r}.",
        )


def validate_allowed_actions(allowed_actions: Any) -> list[str]:
    if not isinstance(allowed_actions, Sequence) or isinstance(allowed_actions, (str, bytes)):
        raise InterruptContractError(
            "interrupt_contract_invalid",
            "The pending interrupt must declare allowed_actions as a non-empty string list.",
        )
    if not allowed_actions or not all(isinstance(action, str) and action for action in allowed_actions):
        raise InterruptContractError(
            "interrupt_contract_invalid",
            "The pending interrupt must declare allowed_actions as a non-empty string list.",
        )
    return [str(action) for action in allowed_actions]


def validate_resume_version(resume_version: Any) -> int:
    try:
        parsed = int(resume_version)
    except (TypeError, ValueError) as exc:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            "The pending interrupt must declare resume_version as an integer >= 1.",
        ) from exc
    if parsed < 1:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            "The pending interrupt must declare resume_version as an integer >= 1.",
        )
    return parsed


def validate_pending_interrupt_contract(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate required interrupt fields before product persistence."""

    interrupt_id = str(payload.get("interrupt_id") or "").strip()
    if not interrupt_id:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            "The pending interrupt must declare interrupt_id.",
        )
    interrupt_type = str(payload.get("type") or "").strip()
    response_operation = str(payload.get("response_operation") or "").strip()
    validate_interrupt_type_and_operation(interrupt_type, response_operation)
    kind = validate_interrupt_kind(payload.get("kind"))
    status = validate_interrupt_status(payload.get("status"))
    allowed_actions = validate_allowed_actions(payload.get("allowed_actions"))
    resume_version = validate_resume_version(payload.get("resume_version"))
    return {
        "interrupt_id": interrupt_id,
        "type": interrupt_type,
        "kind": kind,
        "status": status,
        "response_operation": response_operation,
        "allowed_actions": allowed_actions,
        "resume_version": resume_version,
    }


def delegated_child_requires_fields(pending_interrupt: Mapping[str, Any]) -> None:
    interrupt_type = str(pending_interrupt.get("type") or pending_interrupt.get("interrupt_type") or "").strip()
    response_operation = str(pending_interrupt.get("response_operation") or "").strip()
    if not interrupt_type or not response_operation:
        raise InterruptContractError(
            "interrupt_contract_invalid",
            "Delegated child interrupts must declare type and response_operation.",
        )
    validate_interrupt_type_and_operation(interrupt_type, response_operation)
