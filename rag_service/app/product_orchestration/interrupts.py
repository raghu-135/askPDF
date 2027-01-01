from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Mapping, Optional

from runtime_protocol.model_output_retry import model_output_max_retries

from app.product_orchestration.enums import (
    AgentRunResumeAction,
    HitlSelectionMode,
    InterruptStatus,
    RESUME_ACTIONS,
    TERMINAL_INTERRUPT_STATUSES,
)
from app.db.enums import AgentRunStatus
from app.db.models_sqlmodel import AgentRun
from app.time_utils import iso_utc_z, parse_datetime_utc, utc_now
from runtime_protocol.interrupt_contract import (
    InterruptContractError,
    validate_pending_interrupt_contract,
    validate_resume_version,
)


INTERRUPT_STATUS_PENDING = InterruptStatus.PENDING.value
INTERRUPT_STATUS_RESUMED = InterruptStatus.RESUMED.value
INTERRUPT_STATUS_REJECTED = InterruptStatus.REJECTED.value
INTERRUPT_STATUS_EXPIRED = InterruptStatus.EXPIRED.value

PENDING_INTERRUPT_MAX_BYTES = 16_000
_DEFAULT_PENDING_INTERRUPT_STEP_FAILURE_MAX_BYTES = 120_000
PENDING_INTERRUPT_STRING_LIMIT = 2_000
PENDING_INTERRUPT_LIST_LIMIT = 20
PENDING_INTERRUPT_DICT_LIMIT = 50
SUPPORTED_SPEC_SCHEMA_VERSION = 1
INTERRUPT_RESUME_GUARD_SCHEMA_VERSION = 1
PENDING_INTERRUPT_RESPONSE_OPERATIONS = frozenset({
    "run.resume",
    "run.approval.respond",
    "task.result_review.respond",
    "task.budget_review.respond",
    "task.plan_review.respond",
})
PRODUCT_OWNED_REVIEW_RESPONSE_OPERATIONS = frozenset({
    "task.result_review.respond",
    "task.budget_review.respond",
    "task.plan_review.respond",
})


def product_owned_review_pending(run: Any) -> bool:
    """True when the run awaits a product-owned budget, plan, or result review."""

    if str(getattr(run, "status", "") or "") not in {AgentRunStatus.AWAITING_HUMAN.value}:
        return False
    payload = getattr(run, "pending_interrupt_json", None)
    if not isinstance(payload, Mapping):
        return False
    if str(payload.get("status") or "") != INTERRUPT_STATUS_PENDING:
        return False
    return str(payload.get("response_operation") or "") in PRODUCT_OWNED_REVIEW_RESPONSE_OPERATIONS


def rewrite_runtime_plan_review_interrupt(
    interrupt_value: Mapping[str, Any],
    *,
    plan_revision: int,
    content_hash: str,
    todo_count: int,
    reason: str,
) -> Dict[str, Any]:
    """Normalize a LangGraph HITL plan gate into the product-owned review contract."""

    if str(interrupt_value.get("type") or "") != "plan_review":
        return dict(interrupt_value)
    interrupt_id = str(interrupt_value.get("interrupt_id") or uuid.uuid4())
    try:
        resume_version = validate_resume_version(interrupt_value.get("resume_version"))
    except InterruptContractError as exc:
        raise AgentRunInterruptError(exc.code, exc.message) from exc
    status = str(interrupt_value.get("status") or "").strip()
    if status not in {item.value for item in InterruptStatus}:
        raise AgentRunInterruptError(
            "interrupt_contract_invalid",
            "The pending interrupt must declare a valid status.",
        )
    return {
        "interrupt_id": interrupt_id,
        "type": "plan_review",
        "kind": "approval",
        "response_operation": "task.plan_review.respond",
        "status": status,
        "title": str(interrupt_value.get("title") or "Review research plan"),
        "allowed_actions": ["accept", "accept_edited", "revise"],
        "resume_version": resume_version,
        "plan_revision": int(plan_revision),
        "content_hash": str(content_hash),
        "todo_count": int(todo_count),
        "reason": str(reason or "initial"),
        "continuation_semantics": "checkpoint_same_run",
        "preserves_run_id": True,
        "runtime_operation": "task.plan_review.respond",
        "checkpoint_resume": True,
    }


class AgentRunInterruptError(ValueError):
    """Raised when an interrupt transition request is invalid."""

    def __init__(self, code: str, message: str, *, http_status: int = 409):
        super().__init__(message)
        self.code = code
        self.http_status = http_status


@dataclass
class InterruptResolutionResult:
    run: AgentRun
    outcome: str
    interrupt: Dict[str, Any]
    duplicate: bool = False
    result: Optional[Dict[str, Any]] = None


def pending_interrupt_step_failure_max_bytes() -> int:
    raw = os.environ.get(
        "PENDING_INTERRUPT_STEP_FAILURE_MAX_BYTES",
        str(_DEFAULT_PENDING_INTERRUPT_STEP_FAILURE_MAX_BYTES),
    )
    try:
        parsed = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"PENDING_INTERRUPT_STEP_FAILURE_MAX_BYTES must be an integer, got {raw!r}"
        ) from exc
    if parsed < PENDING_INTERRUPT_MAX_BYTES:
        raise ValueError(
            "PENDING_INTERRUPT_STEP_FAILURE_MAX_BYTES must be at least "
            f"{PENDING_INTERRUPT_MAX_BYTES}"
        )
    return parsed


def compact_interrupt_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 4:
        return "[truncated]"
    if isinstance(value, str):
        text = " ".join(value.split())
        if len(text) <= PENDING_INTERRUPT_STRING_LIMIT:
            return text
        return text[:PENDING_INTERRUPT_STRING_LIMIT].rstrip() + "..."
    if isinstance(value, list):
        return [compact_interrupt_value(item, depth=depth + 1) for item in value[:PENDING_INTERRUPT_LIST_LIMIT]]
    if isinstance(value, dict):
        compacted: Dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= PENDING_INTERRUPT_DICT_LIMIT:
                compacted["_truncated"] = True
                break
            compacted[str(key)] = compact_interrupt_value(item, depth=depth + 1)
        return compacted
    return value


def _bound_step_failure_attempt_rows(step_failure: Mapping[str, Any]) -> dict[str, Any]:
    """Reject attempt histories larger than the configured model-output retry budget."""

    bounded = json.loads(json.dumps(dict(step_failure), ensure_ascii=True))
    max_rows = max(1, model_output_max_retries() + 1)
    attempts = bounded.get("attempts")
    if isinstance(attempts, list) and len(attempts) > max_rows:
        raise ValueError(
            "step_failure attempts exceed model output retry budget "
            f"({len(attempts)} > {max_rows})"
        )
    retry_trace = bounded.get("model_output_retry")
    if isinstance(retry_trace, Mapping):
        trace_attempts = retry_trace.get("attempts")
        if isinstance(trace_attempts, list) and len(trace_attempts) > max_rows:
            raise ValueError(
                "step_failure model_output_retry attempts exceed model output retry budget "
                f"({len(trace_attempts)} > {max_rows})"
            )
    return bounded


def normalize_pending_interrupt_payload(payload: Dict[str, Any], *, requested_at: Optional[datetime] = None) -> Dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("pending interrupt payload must be an object")

    now = requested_at or utc_now()
    step_failure_preserved = None
    payload_to_compact = dict(payload)
    if payload.get("type") == "task_step_failure":
        step_failure = payload.get("step_failure")
        if isinstance(step_failure, Mapping):
            step_failure_preserved = _bound_step_failure_attempt_rows(step_failure)
            payload_to_compact.pop("step_failure", None)
    normalized = compact_interrupt_value(payload_to_compact)
    if not isinstance(normalized, dict):
        normalized = {}
    if step_failure_preserved is not None:
        normalized["step_failure"] = step_failure_preserved
    if payload.get("type") == "tool_approval":
        # Authorization must display exact arguments, including whitespace and
        # nested values. The total byte limit below rejects oversized requests.
        normalized["proposed_tool"] = json.loads(json.dumps(payload.get("proposed_tool"), allow_nan=False))

    interrupt_id = str(normalized.get("interrupt_id") or uuid.uuid4())
    normalized["interrupt_id"] = interrupt_id
    normalized["requested_at"] = str(normalized.get("requested_at") or iso_utc_z(now))

    try:
        contract = validate_pending_interrupt_contract(normalized)
    except InterruptContractError as exc:
        if exc.code == "interrupt_response_operation_invalid":
            raise AgentRunInterruptError(
                exc.code,
                exc.message,
            ) from exc
        raise AgentRunInterruptError(
            exc.code,
            exc.message,
        ) from exc
    normalized.update(contract)
    response_schema = normalized.get("response_schema")
    normalized["response_schema"] = dict(response_schema) if isinstance(response_schema, dict) else {}

    encoded = json.dumps(normalized, ensure_ascii=True, sort_keys=True, default=str)
    encoded_bytes = len(encoded.encode("utf-8"))
    if encoded_bytes > PENDING_INTERRUPT_MAX_BYTES:
        if step_failure_preserved is None or encoded_bytes > pending_interrupt_step_failure_max_bytes():
            raise ValueError("pending interrupt payload is too large")
    return normalized


def pending_interrupt_from_run(run: AgentRun) -> Dict[str, Any]:
    pending = run.pending_interrupt_json if isinstance(run.pending_interrupt_json, dict) else {}
    return dict(pending)


def interrupt_expired(interrupt: Dict[str, Any], now: datetime) -> bool:
    expires_at = parse_datetime_utc(interrupt.get("expires_at"))
    return bool(expires_at and expires_at <= now)


def terminal_decision_matches(interrupt: Dict[str, Any], *, action: str, interrupt_id: str) -> bool:
    decision = interrupt.get("decision")
    if not isinstance(decision, dict):
        return False
    if decision.get("interrupt_id") != interrupt_id:
        return False
    return decision.get("action") == action or decision.get("requested_action") == action


def option_ids(interrupt: Dict[str, Any]) -> set[str]:
    options = interrupt.get("options") if isinstance(interrupt.get("options"), list) else []
    return {
        str(option.get("id"))
        for option in options
        if isinstance(option, dict) and isinstance(option.get("id"), str) and option.get("id")
    }


def canonical_json_hash(value: Any) -> str:
    encoded = json.dumps(value if isinstance(value, dict) else {}, ensure_ascii=True, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def run_interrupt_resume_guard(run: AgentRun) -> Dict[str, Any]:
    spec = run.resolved_spec_json if isinstance(run.resolved_spec_json, dict) else {}
    return {
        "schema_version": INTERRUPT_RESUME_GUARD_SCHEMA_VERSION,
        "spec_schema_version": spec.get("schema_version"),
        "workflow_id": run.workflow_id,
        "workflow_version_id": run.workflow_version_id,
        "workflow_version": run.workflow_version,
        "runtime_binding_hash": canonical_json_hash(dict(run.runtime_binding_json or {})),
        "resolved_spec_hash": canonical_json_hash(spec),
    }


def validate_interrupt_resume_guard(interrupt: Dict[str, Any], run: AgentRun) -> None:
    resume_guard = interrupt.get("resume_guard") if isinstance(interrupt.get("resume_guard"), dict) else {}
    if not resume_guard:
        raise AgentRunInterruptError(
            "interrupt_resume_guard_missing",
            "The pending interrupt is missing run resume guard metadata.",
        )

    expected = run_interrupt_resume_guard(run)
    if resume_guard.get("spec_schema_version") != SUPPORTED_SPEC_SCHEMA_VERSION:
        raise AgentRunInterruptError(
            "interrupt_spec_schema_unsupported",
            "The pending interrupt was created for an unsupported agent workflow schema.",
        )

    fields = (
        "schema_version",
        "spec_schema_version",
        "workflow_id",
        "runtime_binding_hash",
        "resolved_spec_hash",
    )
    mismatched = [field for field in fields if resume_guard.get(field) != expected.get(field)]
    if mismatched:
        raise AgentRunInterruptError(
            "interrupt_resume_guard_mismatch",
            "The pending interrupt resume guard no longer matches the stored agent run.",
        )


def build_interrupt_decision(
    *,
    interrupt_id: str,
    action: str,
    decided_at: datetime,
    edited_payload: Optional[Dict[str, Any]],
    client_metadata: Optional[Dict[str, Any]],
    resume_version: Optional[int],
    selected_option_ids: Optional[list[str]],
) -> Dict[str, Any]:
    decision = {
        "interrupt_id": interrupt_id,
        "action": action,
        "decided_at": iso_utc_z(decided_at),
    }
    if resume_version is not None:
        decision["resume_version"] = resume_version
    if edited_payload is not None:
        decision["edited_payload"] = compact_interrupt_value(edited_payload)
    if selected_option_ids is not None:
        decision["selected_option_ids"] = compact_interrupt_value(selected_option_ids)
    if client_metadata is not None:
        decision["client_metadata"] = compact_interrupt_value(client_metadata)
    return decision

def validate_pending_interrupt_request(
    interrupt: Dict[str, Any],
    *,
    interrupt_id: str,
    action: str,
    resume_token: Optional[str],
    resume_version: Optional[int],
    selected_option_ids: Optional[list[str]],
) -> None:
    if interrupt.get("interrupt_id") != interrupt_id:
        raise AgentRunInterruptError(
            "interrupt_mismatch",
            "The requested interrupt does not match the run's current interrupt.",
        )

    allowed_actions = interrupt.get("allowed_actions") if isinstance(interrupt.get("allowed_actions"), list) else []
    if action not in allowed_actions:
        raise AgentRunInterruptError(
            "interrupt_action_not_allowed",
            f"Action {action!r} is not allowed for this interrupt.",
            http_status=400,
        )

    expected_token = interrupt.get("resume_token")
    if resume_token is not None and expected_token is not None and resume_token != expected_token:
        raise AgentRunInterruptError(
            "resume_token_mismatch",
            "The resume token does not match the current interrupt.",
        )

    if resume_version is not None and int(interrupt.get("resume_version") or 1) != resume_version:
        raise AgentRunInterruptError(
            "resume_version_mismatch",
            "The resume version does not match the current interrupt.",
        )

    if action == AgentRunResumeAction.APPROVE_SELECTED.value:
        valid_option_ids = option_ids(interrupt)
        if not valid_option_ids:
            raise AgentRunInterruptError(
                "interrupt_options_missing",
                "This interrupt does not expose selectable options.",
                http_status=400,
            )
        if not selected_option_ids:
            raise AgentRunInterruptError(
                "interrupt_selection_required",
                "At least one option must be selected.",
                http_status=400,
            )
        invalid_option_ids = sorted(set(map(str, selected_option_ids)) - valid_option_ids)
        if invalid_option_ids:
            raise AgentRunInterruptError(
                "interrupt_selection_invalid",
                f"Selected option ids are invalid: {', '.join(invalid_option_ids)}",
                http_status=400,
            )
        selection_mode = str(interrupt.get("selection_mode") or HitlSelectionMode.SINGLE.value)
        if selection_mode == HitlSelectionMode.SINGLE.value and len(selected_option_ids) != 1:
            raise AgentRunInterruptError(
                "interrupt_selection_count_invalid",
                "This interrupt requires exactly one selected option.",
                http_status=400,
            )
