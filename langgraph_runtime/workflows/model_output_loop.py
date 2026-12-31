"""Invoke an LLM and retry in-thread when parsed output fails validation."""

from __future__ import annotations

import json
from json import JSONDecodeError
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, TypeVar

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from langgraph_runtime.workflows.runtime_invocation import invoke_llm_for_node, llm_retry_observer
from langgraph_runtime.workflows.trace import compact_preview
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_retry import (
    ModelOutputAttempt,
    ModelOutputRetryTrace,
    format_validation_feedback,
    model_output_max_retries,
    retries_exhausted_details,
)

T = TypeVar("T")

_MODEL_OUTPUT_PARSE_ERRORS = (JSONDecodeError, ValidationError, ValueError, TypeError)


def _assistant_reply_message(response: Any, *, parsed_preview: str | None = None) -> AIMessage | None:
    if parsed_preview:
        return AIMessage(content=parsed_preview)
    if isinstance(response, Mapping) and "parsed" in response:
        parsed = response.get("parsed")
        if parsed is not None:
            if hasattr(parsed, "model_dump_json"):
                return AIMessage(content=parsed.model_dump_json())
            if isinstance(parsed, Mapping):
                return AIMessage(content=json.dumps(dict(parsed), ensure_ascii=True))
    raw = response.get("raw") if isinstance(response, Mapping) and "raw" in response else response
    content = getattr(raw, "content", None)
    if isinstance(content, str) and content.strip():
        return AIMessage(content=content)
    if isinstance(raw, Mapping):
        text = raw.get("content")
        if isinstance(text, str) and text.strip():
            return AIMessage(content=text)
    return None


async def invoke_with_model_output_validation(
    *,
    state: Mapping[str, Any],
    config: RunnableConfig,
    node: str,
    started: float,
    messages: List[Any],
    invoke: Callable[[List[Any]], Awaitable[Any]],
    parse: Callable[[Any], T],
    validate: Callable[[T], List[str]],
    model_name: Optional[str],
    failure_data: Optional[Dict[str, Any]] = None,
    max_retries: Optional[int] = None,
    feedback_prefix: str = "## Output validation\n\n",
) -> tuple[T, Any, List[Dict[str, Any]], ModelOutputRetryTrace]:
    budget = model_output_max_retries() if max_retries is None else int(max_retries)
    trace = ModelOutputRetryTrace(max_retries=budget)
    conversation = list(messages)
    transport_attempts, transport_observer = llm_retry_observer()
    last_response: Any = None
    last_parsed: T | None = None

    for attempt_index in range(budget + 1):
        response = await invoke_llm_for_node(
            invoke,
            conversation,
            state=state,
            config=config,
            node=node,
            started=started,
            retry_observer=transport_observer,
            retry_attempts=transport_attempts,
            model_name=model_name,
            failure_data=failure_data,
        )
        last_response = response
        try:
            parsed = parse(response)
        except _MODEL_OUTPUT_PARSE_ERRORS as exc:
            errors = [f"parse_error: {exc}"]
            trace.record(
                ModelOutputAttempt(
                    attempt=attempt_index + 1,
                    validation_errors=tuple(errors),
                    output_preview=compact_preview(str(getattr(response, "content", "")), limit=1200),
                )
            )
            if attempt_index >= budget:
                break
            assistant_reply = _assistant_reply_message(response)
            feedback = HumanMessage(
                content=feedback_prefix
                + format_validation_feedback(errors)
                + "\n\nReturn only the corrected output that satisfies the contract."
            )
            conversation = [*conversation, *( [assistant_reply] if assistant_reply is not None else [] ), feedback]
            continue

        last_parsed = parsed
        errors = validate(parsed)
        if not errors:
            trace.record(ModelOutputAttempt(attempt=attempt_index + 1))
            return parsed, response, transport_attempts, trace

        preview = compact_preview(
            json.dumps(parsed, ensure_ascii=True, default=str)
            if isinstance(parsed, Mapping)
            else (parsed.model_dump_json() if hasattr(parsed, "model_dump_json") else str(parsed)),
            limit=1200,
        )
        trace.record(
            ModelOutputAttempt(
                attempt=attempt_index + 1,
                validation_errors=tuple(errors),
                output_preview=preview,
            )
        )
        if attempt_index >= budget:
            break
        assistant_reply = _assistant_reply_message(response, parsed_preview=preview)
        feedback = HumanMessage(
            content=feedback_prefix
            + format_validation_feedback(errors)
            + "\n\nReturn only the corrected output that satisfies the contract."
        )
        conversation = [*conversation, *( [assistant_reply] if assistant_reply is not None else [] ), feedback]

    details = retries_exhausted_details(trace)
    if last_parsed is not None:
        details["last_output_preview"] = compact_preview(
            json.dumps(last_parsed, ensure_ascii=True, default=str)
            if isinstance(last_parsed, Mapping)
            else (last_parsed.model_dump_json() if hasattr(last_parsed, "model_dump_json") else str(last_parsed)),
            limit=2000,
        )
    raise AgentRuntimeError(
        details["code"],
        details["message"],
        retryable=False,
        details=details,
    )