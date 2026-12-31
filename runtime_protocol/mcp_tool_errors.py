"""Shared MCP tool-argument vs infrastructure error classification."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

TOOL_ARGUMENTS_INVALID = "tool_arguments_invalid"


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


def is_tool_argument_error_code(code: str | None) -> bool:
    return str(code or "").strip() == TOOL_ARGUMENTS_INVALID


def structured_tool_argument_error(
    *,
    tool_name: str,
    message: str,
    validation_errors: list[dict[str, Any]] | None = None,
    code: str = TOOL_ARGUMENTS_INVALID,
) -> dict[str, Any]:
    text = str(message or "Tool arguments are invalid.")
    artifacts: dict[str, Any] = {}
    if validation_errors:
        artifacts["validation_errors"] = validation_errors
    return {
        "ok": False,
        "content": text,
        "sources": [],
        "artifacts": artifacts,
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
        return format_pydantic_validation_message(exc)
    return str(exc)