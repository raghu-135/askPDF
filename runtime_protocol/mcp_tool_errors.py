"""Shared MCP tool-argument vs infrastructure error classification."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

TOOL_ARGUMENTS_INVALID = "tool_arguments_invalid"


class ReadContextToolArgumentError(ValueError):
    """Model-fixable read_context argument mistakes (cursor, target, wire shape)."""


TOOL_RESULT_SIZE_EXCEEDED = "tool_result_size_exceeded"
SUBAGENT_TOOL_INPUT_INVALID = "invalid_tool_arguments"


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


def is_model_fixable_tool_error_code(code: str | None) -> bool:
    normalized = str(code or "").strip()
    return normalized in {TOOL_ARGUMENTS_INVALID, TOOL_RESULT_SIZE_EXCEEDED}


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


def json_safe_validation_errors(exc: ValidationError) -> list[dict[str, Any]]:
    return list(exc.errors(include_context=False))


def tool_argument_error_from_validation(
    exc: ValidationError,
    *,
    tool_name: str,
    code: str = TOOL_ARGUMENTS_INVALID,
) -> "RuntimeError":
    from runtime_protocol.errors import RuntimeError

    return tool_arguments_invalid_error(exc, tool_name=tool_name, code=code)


def tool_arguments_invalid_error(
    exc: ValidationError,
    *,
    tool_name: str,
    code: str = TOOL_ARGUMENTS_INVALID,
) -> "RuntimeError":
    from runtime_protocol.errors import RuntimeError

    message = format_pydantic_validation_message(exc)
    return RuntimeError(
        code,
        message,
        retryable=True,
        details={"validation_errors": json_safe_validation_errors(exc), "tool_name": tool_name},
    )
