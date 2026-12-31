"""Shared MCP tool-argument vs infrastructure error classification."""

from __future__ import annotations

import re
from typing import Any, Mapping

from pydantic import ValidationError

TOOL_ARGUMENTS_INVALID = "tool_arguments_invalid"
INVALID_TOOL_ARGUMENTS = "invalid_tool_arguments"

_TOOL_ARGUMENT_CODES = frozenset({
    TOOL_ARGUMENTS_INVALID,
    INVALID_TOOL_ARGUMENTS,
    "subagent_action_invalid",
    "input_validation_error",
})

_ARGUMENT_VALIDATION_MARKERS = (
    re.compile(r"validation error for \w+", re.IGNORECASE),
    re.compile(r"input validation error", re.IGNORECASE),
    re.compile(r"provide exactly one of", re.IGNORECASE),
    re.compile(r"is not one of \[", re.IGNORECASE),
    re.compile(r"field required", re.IGNORECASE),
    re.compile(r"missing argument", re.IGNORECASE),
)


def format_pydantic_validation_message(exc: ValidationError) -> str:
    lines: list[str] = []
    for issue in exc.errors():
        loc = ".".join(str(part) for part in issue.get("loc") or ())
        msg = str(issue.get("msg") or "").strip()
        if loc and msg:
            lines.append(f"{loc}: {msg}")
        elif msg:
            lines.append(msg)
    return "; ".join(lines) if lines else str(exc)


def looks_like_tool_argument_message(message: str) -> bool:
    text = str(message or "").strip()
    if not text:
        return False
    return any(pattern.search(text) for pattern in _ARGUMENT_VALIDATION_MARKERS)


def is_tool_argument_error_code(code: str | None) -> bool:
    return str(code or "").strip() in _TOOL_ARGUMENT_CODES


def exception_looks_like_tool_argument_validation(exc: BaseException) -> bool:
    if isinstance(exc, ValidationError):
        return True
    if isinstance(exc, ValueError) and looks_like_tool_argument_message(str(exc)):
        return True
    return looks_like_tool_argument_message(str(exc))


def structured_tool_argument_error(
    *,
    tool_name: str,
    message: str,
    code: str = TOOL_ARGUMENTS_INVALID,
) -> dict[str, Any]:
    text = str(message or "Tool arguments are invalid.")[:700]
    return {
        "ok": False,
        "content": text,
        "sources": [],
        "artifacts": {},
        "warnings": [code],
        "error": {
            "code": code,
            "message": text,
            "type": "ToolArgumentValidationError",
            "retryable": True,
            "evidence_gap": False,
        },
        "metrics": {
            "elapsed_ms": 0.0,
            "result_chars": len(text),
            "source_count": 0,
            "warning_count": 1,
        },
        "trace": {"tool_name": tool_name},
    }


def tool_argument_validation_message(exc: BaseException) -> str:
    if isinstance(exc, ValidationError):
        return format_pydantic_validation_message(exc)[:700]
    return str(exc)[:700]


def error_mapping_from_envelope(error: Mapping[str, Any] | None) -> tuple[str, str, bool] | None:
    if not isinstance(error, Mapping):
        return None
    code = str(error.get("code") or "")
    message = str(error.get("message") or error.get("content") or "")
    if not code and not message:
        return None
    retryable = bool(error.get("retryable", is_tool_argument_error_code(code)))
    return code or "tool_execution_failed", message, retryable