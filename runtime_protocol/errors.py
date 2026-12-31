"""Framework-neutral runtime errors."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Optional, Sequence

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Authorization:\s*Bearer\s+\S+", re.IGNORECASE), "Authorization: Bearer [REDACTED]"),
    (re.compile(r"Bearer\s+\S+", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"), "sk-[REDACTED]"),
    (
        re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)(\S+)"),
        r"\1[REDACTED]",
    ),
)

_RUNTIME_ERROR_DETAILS_ALLOWLIST = frozenset({
    "exception_type",
    "message",
    "node_id",
    "operation_id",
    "validation_errors",
    "non_terminal_todo_ids",
    "framework",
    "builder_id",
    "model_output_retry",
    "support_level",
    "disabled_reason",
    "explanation",
})


def _redact_sensitive_text(text: str) -> str:
    redacted = str(text or "")
    for pattern, replacement in _REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def sanitized_exception_details(
    exc: BaseException,
    *,
    node_id: str | None = None,
    operation_id: str | None = None,
) -> dict[str, Any]:
    """Bounded exception fields safe for error_json and trace UI (no secrets)."""

    message = _redact_sensitive_text(str(exc).strip() or exc.__class__.__name__)
    if len(message) > 500:
        message = message[:497] + "..."
    details: dict[str, Any] = {
        "exception_type": exc.__class__.__name__,
        "message": message,
    }
    if node_id:
        details["node_id"] = str(node_id)[:128]
    if operation_id:
        details["operation_id"] = str(operation_id)[:128]
    validation_errors = getattr(exc, "errors", None)
    if callable(validation_errors):
        try:
            raw_errors = validation_errors()
        except Exception:
            raw_errors = ()
        if isinstance(raw_errors, Sequence):
            details["validation_errors"] = [
                {
                    "loc": ".".join(str(part) for part in (item.get("loc") or ()) if str(part))[:200],
                    "msg": _redact_sensitive_text(str(item.get("msg") or ""))[:300],
                    "type": str(item.get("type") or "")[:64],
                }
                for item in raw_errors[:8]
                if isinstance(item, Mapping)
            ]
    return details


@dataclass
class RuntimeError(Exception):
    code: str
    safe_message: str
    retryable: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)
    runtime_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        Exception.__init__(self, self.safe_message)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def capability_unsupported(
        cls,
        *,
        operation_id: str,
        framework: str,
        builder_id: str,
        explanation: str,
    ) -> "RuntimeError":
        """Build the stable error returned by unsupported adapter defaults."""

        return cls(
            code="runtime_capability_unsupported",
            safe_message="The requested runtime operation is not supported",
            retryable=False,
            details={
                "operation_id": operation_id,
                "framework": framework,
                "builder_id": builder_id,
                "support_level": "unsupported",
                "explanation": explanation,
            },
        )

    @classmethod
    def capability_unavailable(
        cls,
        *,
        operation_id: str,
        framework: str,
        builder_id: str,
        support_level: str,
        disabled_reason: str,
        retryable: bool = False,
        code: str = "runtime_capability_unavailable",
        safe_message: str = "The requested runtime operation is unavailable for this run",
        details: Optional[Mapping[str, Any]] = None,
    ) -> "RuntimeError":
        return cls(
            code=code,
            safe_message=safe_message,
            retryable=retryable,
            details={
                **dict(details or {}),
                "operation_id": operation_id,
                "framework": framework,
                "builder_id": builder_id,
                "support_level": support_level,
                "disabled_reason": disabled_reason,
            },
        )

    @classmethod
    def from_exception(
        cls,
        exc: BaseException,
        *,
        code: str = "runtime_error",
        retryable: bool = False,
        safe_message: Optional[str] = None,
        details: Optional[Mapping[str, Any]] = None,
        node_id: str | None = None,
        operation_id: str | None = None,
    ) -> "RuntimeError":
        merged = {
            **sanitized_exception_details(exc, node_id=node_id, operation_id=operation_id),
            **dict(details or {}),
        }
        if isinstance(exc, cls):
            allowed_details = {
                key: value
                for key, value in dict(exc.details or {}).items()
                if key in _RUNTIME_ERROR_DETAILS_ALLOWLIST
            }
            merged = {**allowed_details, **merged}
            return cls(
                code=str(exc.code or code),
                safe_message=_redact_sensitive_text(safe_message or str(exc.safe_message or exc)),
                retryable=bool(exc.retryable if safe_message is None else retryable),
                details=merged,
                runtime_metadata=dict(exc.runtime_metadata or {}),
            )
        return cls(
            code=code,
            safe_message=_redact_sensitive_text(safe_message or str(exc) or exc.__class__.__name__),
            retryable=retryable,
            details=merged,
        )
