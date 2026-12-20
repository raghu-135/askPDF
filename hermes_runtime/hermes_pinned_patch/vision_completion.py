"""Hermes gateway helpers for multimodal compaction, wire sanitization, and vision retry."""

from __future__ import annotations

from typing import Any, Callable

from runtime_protocol.mcp_media import (
    compact_message_images,
    is_vision_unsupported_error,
    mark_runtime_vision_downgrade,
    runtime_vision_downgraded,
    sanitize_messages_for_provider,
    strip_image_blocks_from_messages,
)


def _provider_model_key(agent: Any) -> str:
    provider = str(getattr(agent, "provider", "") or "").strip()
    model = str(getattr(agent, "model", "") or "").strip()
    return f"{provider}:{model}" if provider else model


def record_hermes_image_rejecting_model(agent: Any) -> None:
    """Align askPDF runtime vision downgrade with Hermes per-model image stripping."""
    key = _provider_model_key(agent)
    if not key:
        return
    rejecting = getattr(agent, "_image_rejecting_models", None)
    if rejecting is None:
        agent._image_rejecting_models = {key}
        return
    if isinstance(rejecting, set):
        rejecting.add(key)
    else:
        agent._image_rejecting_models = set(rejecting) | {key}


def prepare_api_messages(agent: Any, api_messages: list[Any]) -> list[Any]:
    """Compact/strip multimodal history for the outbound request."""
    if not isinstance(api_messages, list):
        return api_messages
    model_name = str(getattr(agent, "model", "") or "")
    prepared = compact_message_images(api_messages, keep_last=1)
    if runtime_vision_downgraded(model_name):
        prepared = strip_image_blocks_from_messages(prepared)
    return sanitize_messages_for_provider(prepared)


def _downgrade_and_build_retry_kwargs(
    agent: Any,
    model_name: str,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    mark_runtime_vision_downgrade(model_name)
    record_hermes_image_rejecting_model(agent)
    retry_kwargs = dict(kwargs)
    retry_messages = strip_image_blocks_from_messages(retry_kwargs.get("messages") or [])
    retry_kwargs["messages"] = sanitize_messages_for_provider(retry_messages)
    return retry_kwargs


def invoke_api_call_with_vision_retry(
    agent: Any,
    api_kwargs: dict[str, Any],
    *,
    call: Callable[..., Any],
    **call_kwargs: Any,
) -> Any:
    """Run one LLM API call (streaming or not); on vision rejection downgrade, strip images, and retry once."""
    kwargs = dict(api_kwargs)
    messages = kwargs.get("messages")
    if isinstance(messages, list):
        kwargs["messages"] = sanitize_messages_for_provider(messages)
    model_name = str(getattr(agent, "model", "") or "")
    try:
        return call(agent, kwargs, **call_kwargs)
    except Exception as exc:
        if not model_name or not is_vision_unsupported_error(exc):
            raise
        return call(agent, _downgrade_and_build_retry_kwargs(agent, model_name, kwargs), **call_kwargs)


__all__ = [
    "invoke_api_call_with_vision_retry",
    "prepare_api_messages",
    "record_hermes_image_rejecting_model",
]