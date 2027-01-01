from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, Callable, Dict, Optional

import httpx
from openai import APIConnectionError, APITimeoutError, APIStatusError, RateLimitError

from runtime_protocol.model_errors import is_context_length_error


logger = logging.getLogger(__name__)

_RETRYABLE_HTTPX_TRANSPORT = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.WriteTimeout,
    httpx.PoolTimeout,
)


def http_status_code_from_exception(exc: BaseException) -> Optional[int]:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    response = getattr(exc, "response", None)
    if response is not None:
        nested_status = getattr(response, "status_code", None)
        if isinstance(nested_status, int):
            return nested_status
    return None


def is_retryable_transport_exception(exc: BaseException) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
        return True
    return isinstance(exc, _RETRYABLE_HTTPX_TRANSPORT)


def is_retryable_model_error(exc: BaseException | str) -> tuple[bool, str]:
    if isinstance(exc, str):
        if is_context_length_error(exc):
            return False, ""
        return False, ""
    err_str = str(exc)
    if is_context_length_error(err_str):
        return False, ""
    if is_retryable_transport_exception(exc):
        return True, f"Retryable transport error ({type(exc).__name__})"
    if isinstance(exc, (APIStatusError, httpx.HTTPStatusError)):
        status_code = http_status_code_from_exception(exc)
        if status_code in {408, 409, 429} or (status_code is not None and status_code >= 500):
            return True, f"Retryable OpenAI-compatible API error ({status_code})"
        return False, ""
    status_code = http_status_code_from_exception(exc)
    if status_code in {408, 409, 429} or (status_code is not None and status_code >= 500):
        return True, f"Retryable OpenAI-compatible API error ({status_code})"
    return False, ""


def _compact_error_message(value: Any, *, limit: int = 500) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


async def invoke_with_retry(
    func,
    *args,
    retry_observer: Optional[Callable[[Dict[str, Any]], Any]] = None,
    **kwargs,
):
    max_retries = 10
    base_delay = 2
    for i in range(max_retries):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            is_retryable, reason = is_retryable_model_error(e)
            if is_retryable:
                delay = base_delay * (2 ** min(i, 4))
                if retry_observer is not None:
                    event = {
                        "attempt": i + 1,
                        "delay_ms": delay * 1000,
                        "reason": reason,
                        "http_status_code": http_status_code_from_exception(e),
                        "exception_type": type(e).__name__,
                        "exception_message": _compact_error_message(e),
                    }
                    observed = retry_observer(event)
                    if inspect.isawaitable(observed):
                        await observed
                logger.warning("%s. Retrying in %ss... (Attempt %s/%s)", reason, delay, i + 1, max_retries)
                await asyncio.sleep(delay)
                continue
            raise
    raise Exception("Max retries reached while waiting for model to become available.")
