"""Classify provider LLM errors for runtime events and UI."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Optional


def _extract_http_status_code(err_str: str) -> Optional[int]:
    patterns = (
        r"status(?:_code)?[=:]\s*(\d{3})",
        r"error code:\s*(\d{3})",
        r"\b(\d{3})\b",
    )
    for pattern in patterns:
        match = re.search(pattern, err_str)
        if match:
            try:
                return int(match.group(1))
            except Exception:
                return None
    return None


def _is_retryable_http_status(status_code: int) -> bool:
    return status_code in {408, 409, 429} or status_code >= 500

CONTEXT_LENGTH_EXCEEDED = "context_length_exceeded"

_CONTEXT_LENGTH_PATTERNS = (
    re.compile(r"context_length_exceeded", re.IGNORECASE),
    re.compile(r"maximum context length", re.IGNORECASE),
    re.compile(r"max(?:imum)?\s+tokens", re.IGNORECASE),
    re.compile(r"context window", re.IGNORECASE),
    re.compile(r"prompt is too long", re.IGNORECASE),
    re.compile(r"token limit", re.IGNORECASE),
)

_TRUNCATION_FINISH_REASONS = frozenset({"length", "max_tokens"})


def is_context_length_error(message: str) -> bool:
    text = str(message or "")
    if not text.strip():
        return False
    return any(pattern.search(text) for pattern in _CONTEXT_LENGTH_PATTERNS)


def redact_provider_error_text(message: str) -> str:
    text = str(message or "").strip()
    text = re.sub(r'"user_id"\s*:\s*"[^"]*"', '"user_id": "<redacted>"', text, flags=re.IGNORECASE)
    text = re.sub(r'"organization_id"\s*:\s*"[^"]*"', '"organization_id": "<redacted>"', text, flags=re.IGNORECASE)
    text = re.sub(r'"api_key"\s*:\s*"[^"]*"', '"api_key": "<redacted>"', text, flags=re.IGNORECASE)
    return text


def _timeout_seconds_from_httpx_config(value: Any, *, component: str | None = None) -> int | None:
    if value is None:
        return None
    if component and isinstance(value, Mapping):
        return _timeout_seconds_from_httpx_config(value.get(component))
    if component and not isinstance(value, (int, float, Mapping)):
        component_value = getattr(value, component, None)
        if component_value is not None:
            try:
                seconds = float(component_value)
            except (TypeError, ValueError):
                return None
            return int(seconds) if math.isfinite(seconds) and seconds > 0 else None
    if isinstance(value, (int, float)):
        seconds = float(value)
        return int(seconds) if math.isfinite(seconds) and seconds > 0 else None
    read = getattr(value, "read", None)
    if read is not None and component in (None, "read"):
        try:
            seconds = float(read)
        except (TypeError, ValueError):
            return None
        return int(seconds) if math.isfinite(seconds) and seconds > 0 else None
    if isinstance(value, Mapping):
        if component:
            return _timeout_seconds_from_httpx_config(value.get(component))
        for key in ("read", "pool", "connect", "write"):
            nested = _timeout_seconds_from_httpx_config(value.get(key))
            if nested is not None:
                return nested
    return None


def _exception_cause_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__
    return chain


def _httpx_timeout_component(exc: BaseException) -> str | None:
    try:
        import httpx
    except ImportError:
        return None
    for item in _exception_cause_chain(exc):
        if isinstance(item, httpx.ConnectTimeout):
            return "connect"
        if isinstance(item, httpx.ReadTimeout):
            return "read"
        if isinstance(item, httpx.WriteTimeout):
            return "write"
        if isinstance(item, httpx.PoolTimeout):
            return "pool"
        if isinstance(item, httpx.TimeoutException):
            return "read"
    return None


def _timeout_request_exception(exc: BaseException) -> BaseException | None:
    for item in _exception_cause_chain(exc):
        try:
            import httpx

            if isinstance(item, httpx.TimeoutException):
                return item
        except ImportError:
            pass
        try:
            from openai import APITimeoutError

            if isinstance(item, APITimeoutError):
                return item
        except ImportError:
            pass
    return None


def _timeout_seconds_from_failed_request(exc: BaseException) -> int | None:
    timeout_exc = _timeout_request_exception(exc)
    if timeout_exc is None:
        return None
    component = _httpx_timeout_component(exc) or "read"
    request = getattr(timeout_exc, "request", None)
    if request is not None:
        extensions = getattr(request, "extensions", None)
        if isinstance(extensions, dict):
            seconds = _timeout_seconds_from_httpx_config(extensions.get("timeout"), component=component)
            if seconds is not None:
                return seconds
    return _timeout_seconds_from_httpx_config(getattr(timeout_exc, "timeout", None), component=component)


def classify_transport_exception(exc: BaseException) -> Mapping[str, Any] | None:
    if _timeout_request_exception(exc) is None:
        return None
    return {
        "code": "llm_request_timeout",
        "retryable": True,
        "timeout_seconds": _timeout_seconds_from_failed_request(exc),
    }


def user_facing_model_error(
    message: str,
    classified: Mapping[str, Any] | None = None,
    *,
    exc: BaseException | None = None,
) -> dict[str, Any]:
    runtime_metadata: Mapping[str, Any] | None = None
    if exc is not None:
        from runtime_protocol.errors import RuntimeError as RuntimeExecutionError

        if isinstance(exc, RuntimeExecutionError):
            runtime_metadata = {"code": str(exc.code), "retryable": bool(exc.retryable)}
    metadata = dict(
        classified
        or runtime_metadata
        or (classify_transport_exception(exc) if exc is not None else None)
        or classify_model_error_message(message)
    )
    code = str(metadata.get("code") or "model_call_failed")
    redacted = redact_provider_error_text(message)
    if code == CONTEXT_LENGTH_EXCEEDED:
        safe_message = (
            "The model rejected this prompt because it exceeded the model context window. "
            "Lower the context size or reduce attached documents and history, then try again."
        )
    elif code == "provider_request_rejected":
        safe_message = "The model provider rejected this request. Check the model name and try again."
    elif code == "llm_request_timeout":
        seconds = metadata.get("timeout_seconds")
        model_label = ""
        if exc is not None:
            model_label = str(getattr(exc, "model_name", None) or getattr(exc, "model", None) or "").strip()
        if seconds and model_label:
            safe_message = f"LLM request timed out after {seconds} s (model {model_label})."
        elif seconds:
            safe_message = f"LLM request timed out after {seconds} s."
        elif redacted:
            safe_message = redacted[:700]
        else:
            safe_message = "The model request timed out before a response arrived."
    elif code == "model_output_retries_exhausted":
        safe_message = redacted[:700] if redacted else message[:700]
    elif code == "answer_empty":
        safe_message = "The answer synthesizer returned no user-facing content."
    elif not redacted:
        safe_message = "The model call failed."
    else:
        safe_message = redacted[:700]
    payload: dict[str, Any] = {
        "code": code,
        "safe_message": safe_message,
        "retryable": bool(metadata.get("retryable", False)),
    }
    if metadata.get("http_status_code") is not None:
        payload["http_status_code"] = metadata["http_status_code"]
    return payload


def classify_model_error_message(message: str) -> Mapping[str, Any]:
    """Return stable error metadata for provider failures."""

    text = str(message or "")
    if is_context_length_error(text):
        return {"code": CONTEXT_LENGTH_EXCEEDED, "retryable": False}
    status_code = _extract_http_status_code(text)
    if status_code is not None and not _is_retryable_http_status(status_code):
        return {"code": "provider_request_rejected", "retryable": False, "http_status_code": status_code}
    if status_code is not None and _is_retryable_http_status(status_code):
        return {
            "code": "provider_transient_error",
            "retryable": True,
            "http_status_code": status_code,
        }
    return {"code": "model_call_failed", "retryable": False}


def output_was_truncated(finish_reason: Any) -> bool:
    return str(finish_reason or "").strip().lower() in _TRUNCATION_FINISH_REASONS
