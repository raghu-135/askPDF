"""Shared model-output validation retry budget (PR A faithful output rule)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from json import JSONDecodeError

from pydantic import ValidationError

from runtime_protocol.model_output_invalid import ModelOutputInvalid
from runtime_protocol.mcp_tool_errors import (
    TOOL_ARGUMENTS_INVALID,
    is_model_fixable_tool_error_code,
)

MODEL_OUTPUT_RETRIES_EXHAUSTED = "model_output_retries_exhausted"

# LangGraph deep-research nodes that pause with model-output validation (not todo ids).
MODEL_OUTPUT_MODEL_STEP_IDS = frozenset({
    "deep_task_planner",
    "deep_task_synthesizer",
    "evidence_critic",
})

STEP_KIND_MODEL = "model_step"
STEP_KIND_TODO = "todo"


def model_output_max_retries() -> int:
    raw = os.getenv("MODEL_OUTPUT_MAX_RETRIES", "2").strip()
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError("MODEL_OUTPUT_MAX_RETRIES must be an integer") from exc
    if value < 0:
        raise RuntimeError("MODEL_OUTPUT_MAX_RETRIES must be >= 0")
    return value


@dataclass
class ModelOutputAttempt:
    attempt: int
    validation_errors: tuple[str, ...] = ()
    output_preview: str | None = None
    finish_reason: str | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"attempt": self.attempt}
        if self.validation_errors:
            payload["validation_errors"] = list(self.validation_errors)
        if self.output_preview:
            payload["output_preview"] = self.output_preview
        if self.finish_reason:
            payload["finish_reason"] = self.finish_reason
        return payload


@dataclass
class ModelOutputRetryTrace:
    max_retries: int
    attempts: list[ModelOutputAttempt] = field(default_factory=list)

    def record(self, attempt: ModelOutputAttempt) -> None:
        self.attempts.append(attempt)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_retries": self.max_retries,
            "attempts": [item.to_trace_dict() for item in self.attempts],
            "attempt_count": len(self.attempts),
        }


def format_validation_feedback(errors: Sequence[str]) -> str:
    lines = [str(item).strip() for item in errors if str(item).strip()]
    if not lines:
        return "The previous response did not satisfy the required output contract."
    return "Validation failed for the previous response:\n- " + "\n- ".join(lines)


def retries_exhausted_details(
    trace: ModelOutputRetryTrace,
    *,
    code: str = MODEL_OUTPUT_RETRIES_EXHAUSTED,
    message: str | None = None,
) -> dict[str, Any]:
    if message is None:
        attempts = trace.attempts
        last_errors: tuple[str, ...] = ()
        if attempts:
            last_errors = attempts[-1].validation_errors
        if last_errors and any("no user-facing content" in item.casefold() for item in last_errors):
            message = (
                f"Model returned an empty answer after {len(attempts)} attempt"
                f"{'' if len(attempts) == 1 else 's'}."
            )
        else:
            message = "Model output did not pass validation within the configured retry budget."
    return {
        "code": code,
        "message": message,
        "model_output_retry": trace.to_dict(),
    }


def step_failure_from_model_output_error(
    exc: BaseException,
    *,
    step_id: str,
    todo_id: str | None = None,
) -> dict[str, Any]:
    """Graph state fragment for pause-after-exhausted model-output retries."""

    from runtime_protocol.errors import RuntimeError as AgentRuntimeError

    if isinstance(exc, AgentRuntimeError):
        code = str(exc.code or MODEL_OUTPUT_RETRIES_EXHAUSTED)
        message = str(getattr(exc, "safe_message", None) or exc)
        details = dict(exc.details) if isinstance(exc.details, Mapping) else {}
    else:
        code = MODEL_OUTPUT_RETRIES_EXHAUSTED
        message = str(exc)
        details = {}
    trace = details.get("model_output_retry") if isinstance(details.get("model_output_retry"), Mapping) else {}
    attempts = trace.get("attempts") if isinstance(trace.get("attempts"), list) else []
    step_name = str(step_id or "").strip()
    is_model_step = step_name in MODEL_OUTPUT_MODEL_STEP_IDS and not str(todo_id or "").strip()
    step_kind = STEP_KIND_MODEL if is_model_step else STEP_KIND_TODO
    failure: dict[str, Any] = {
        "step_kind": step_kind,
        "step_id": step_name,
        "error_code": code,
        "error_message": message,
        "attempts": list(attempts),
        "model_output_retry": trace,
    }
    if not is_model_step:
        failure["todo_id"] = str(todo_id or step_id)
    return {
        "task_controller_route": "pause",
        "task_controller_reason": "step_failure",
        "task_step_failure": failure,
    }


def is_model_output_validation_error(exc: BaseException) -> bool:
    """Errors that should consume the shared model-output retry budget."""
    return isinstance(exc, (ModelOutputInvalid, ValidationError, JSONDecodeError))


def is_tool_argument_validation_error(exc: BaseException) -> bool:
    """Distinguish fixable tool argument mistakes from infrastructure failures."""
    from runtime_protocol.errors import RuntimeError as AgentRuntimeError

    if isinstance(exc, AgentRuntimeError):
        return is_model_fixable_tool_error_code(str(exc.code or ""))
    return False


def tool_argument_validation_code(exc: BaseException, *, default: str = TOOL_ARGUMENTS_INVALID) -> str:
    from runtime_protocol.errors import RuntimeError as AgentRuntimeError

    if isinstance(exc, AgentRuntimeError) and str(exc.code or "").strip():
        return str(exc.code)
    return default


