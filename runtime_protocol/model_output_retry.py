"""Shared model-output validation retry budget (PR A faithful output rule)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from pydantic import ValidationError

MODEL_OUTPUT_RETRIES_EXHAUSTED = "model_output_retries_exhausted"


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
) -> dict[str, Any]:
    return {
        "code": code,
        "message": "Model output did not pass validation within the configured retry budget.",
        "model_output_retry": trace.to_dict(),
    }


def is_tool_argument_validation_error(exc: BaseException) -> bool:
    """Distinguish fixable tool argument mistakes from infrastructure failures."""
    from runtime_protocol.errors import RuntimeError as AgentRuntimeError

    if isinstance(exc, (ValueError, TypeError)):
        return True
    if isinstance(exc, ValidationError):
        return True
    if isinstance(exc, AgentRuntimeError):
        code = str(exc.code or "")
        return code in {
            "browser_invalid_url",
            "invalid_tool_arguments",
            "tool_arguments_invalid",
            "subagent_action_invalid",
            "subagent_tool_not_permitted",
        }
    return False

