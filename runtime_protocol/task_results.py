"""Single authoritative normalization for neutral runtime task results."""

from __future__ import annotations

from typing import Any, Mapping

from runtime_protocol.contracts import (
    RUNTIME_TASK_RESULT_TEXT_CHAR_LIMIT,
    RuntimeArtifact,
    RuntimeCourseCorrectionOutcome,
    RuntimeTaskResult,
    RuntimeTaskResultStatus,
)
from runtime_protocol.validation import validate_runtime_result_envelope


class RuntimeTaskResultValidationError(ValueError):
    """A runtime task result violates the neutral result contract."""

_CONTROL = frozenset({
    "status", "warnings", "gaps", "uncovered_gaps", "error", "usage", "framework_details",
    "artifacts", "structured", "structured_output", "correction_outcomes", "text",
})
_FORBIDDEN_ALIASES = frozenset({"output", "content", "result", "message", "summary", "answer"})


def _objects(value: Any) -> tuple[Mapping[str, Any], ...]:
    return tuple(dict(item) for item in value if isinstance(item, Mapping)) if isinstance(value, (list, tuple)) else ()


def _gap_line(item: Any) -> str | None:
    if isinstance(item, str):
        text = item.strip()
        return text or None
    if isinstance(item, Mapping):
        for key in ("message", "summary", "text", "description"):
            raw = item.get(key)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
        code = str(item.get("code") or "").strip()
        return code.replace("_", " ") if code else None
    if item is None:
        return None
    text = str(item).strip()
    return text or None


def _strings(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    if isinstance(value, (list, tuple)):
        lines = [_gap_line(item) for item in value]
        return tuple(line for line in lines if line)
    return ()


def normalize_runtime_task_result(
    value: Any,
    *,
    artifacts: tuple[RuntimeArtifact, ...] = (),
    usage: Mapping[str, Any] | None = None,
    framework_details: Mapping[str, Any] | None = None,
    structured_output_requested: bool = False,
    structured_validation_error: Exception | None = None,
) -> RuntimeTaskResult:
    data = dict(value) if isinstance(value, Mapping) else {}
    if isinstance(value, Mapping):
        alias_hits = sorted(key for key in data if key in _FORBIDDEN_ALIASES)
        if alias_hits:
            raise RuntimeTaskResultValidationError(
                f"runtime task result uses deprecated alias fields: {', '.join(alias_hits)}"
            )
        try:
            validate_runtime_result_envelope({"status": value.get("status"), "task_result": value})
        except Exception as exc:
            raise RuntimeTaskResultValidationError(str(exc)) from exc
        status = RuntimeTaskResultStatus(str(data["status"]))
    else:
        raise RuntimeTaskResultValidationError("runtime task results must be envelope objects, not raw strings")
    text = data.get("text")
    if text is not None and not isinstance(text, str):
        raise RuntimeTaskResultValidationError("text must be a string when present")
    text = str(text).strip() if isinstance(text, str) else None
    if isinstance(data.get("structured"), Mapping) or data.get("uncovered_gaps") is not None:
        raise RuntimeTaskResultValidationError(
            "runtime task result must use structured_output and gaps, not structured or uncovered_gaps"
        )
    structured = data.get("structured_output")
    if structured is not None and not isinstance(structured, Mapping):
        raise RuntimeTaskResultValidationError("structured_output must be an object when present")
    warnings = list(_objects(data.get("warnings")))
    gaps = _strings(data.get("gaps"))
    if structured_validation_error is not None:
        raise RuntimeTaskResultValidationError(str(structured_validation_error)) from structured_validation_error
    if structured_output_requested and structured is None:
        raise RuntimeTaskResultValidationError("structured_output was required but missing")
    if text is not None and len(text) > RUNTIME_TASK_RESULT_TEXT_CHAR_LIMIT:
        raise RuntimeTaskResultValidationError("text exceeds the runtime task result limit")
    error = dict(data["error"]) if isinstance(data.get("error"), Mapping) else None
    if not (text or structured or artifacts):
        status = RuntimeTaskResultStatus.FAILED
        error = error or {"code": "task_result_empty", "retryable": True}
    elif (warnings or gaps) and status not in {
        RuntimeTaskResultStatus.FAILED,
        RuntimeTaskResultStatus.TIMED_OUT,
        RuntimeTaskResultStatus.CANCELLED,
    }:
        status = RuntimeTaskResultStatus.COMPLETED_WITH_WARNINGS
    return RuntimeTaskResult(
        status=status,
        text=text,
        structured_output=dict(structured) if isinstance(structured, Mapping) else None,
        artifacts=artifacts,
        warnings=tuple(warnings),
        gaps=gaps,
        usage=dict(usage or data.get("usage") or {}),
        error=error,
        framework_details=dict(framework_details or data.get("framework_details") or {}),
        correction_outcomes=tuple(
            RuntimeCourseCorrectionOutcome(
                correction_id=str(item.get("correction_id") or ""),
                operation_id=str(item.get("operation_id") or ""),
                state=str(item.get("state") or "unresolved"),
                runtime_plan_revision=int(item["runtime_plan_revision"]) if item.get("runtime_plan_revision") else None,
                linked_run_id=str(item["linked_run_id"]) if item.get("linked_run_id") else None,
                todo_ids=tuple(str(item) for item in item.get("todo_ids") or []),
                artifact_ids=tuple(str(item) for item in item.get("artifact_ids") or []),
                explanation=str(item["explanation"]) if item.get("explanation") is not None else None,
                unresolved_reason=str(item["unresolved_reason"]) if item.get("unresolved_reason") is not None else None,
            )
            for item in data.get("correction_outcomes") or []
            if isinstance(item, Mapping)
        ),
    )


def runtime_delivery_answer_text(result: Mapping[str, Any]) -> str:
    """Read the user-visible answer text from a runtime or product delivery mapping."""

    if not isinstance(result, Mapping):
        return ""
    nested = result.get("runtime_task_result")
    if isinstance(nested, Mapping):
        text = str(nested.get("text") or "").strip()
        if text:
            return text
    task_result = result.get("task_result")
    if isinstance(task_result, Mapping):
        text = str(task_result.get("text") or "").strip()
        if text:
            return text
    for key in ("final_answer", "answer", "text"):
        text = str(result.get(key) or "").strip()
        if text:
            return text
    return ""


def runtime_task_result_summary(result: RuntimeTaskResult) -> dict[str, Any]:
    return {
        "outcome": result.status.value,
        "output_shape": "structured" if result.structured_output is not None else "text" if result.text else "artifacts" if result.artifacts else "empty",
        "warning_count": len(result.warnings),
        "gap_count": len(result.gaps),
        "artifact_ids": [item.artifact_id for item in result.artifacts if item.artifact_id],
        "usage": dict(result.usage),
    }
