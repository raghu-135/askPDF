"""Invoke an LLM and retry in-thread when parsed output fails validation."""

from __future__ import annotations

import json
from json import JSONDecodeError
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, TypeVar

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from pydantic import ValidationError

from langgraph_runtime.workflows.runtime_invocation import invoke_llm_for_node, llm_retry_observer
from runtime_protocol.trace import compact_preview
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_invalid import ModelOutputInvalid
from runtime_protocol.model_output_retry import (
    ModelOutputAttempt,
    ModelOutputRetryBudget,
    ModelOutputRetryTrace,
    format_validation_feedback,
    model_output_max_retries,
    retries_exhausted_details,
)

T = TypeVar("T")

_MODEL_OUTPUT_PARSE_ERRORS = (ModelOutputInvalid, JSONDecodeError, ValidationError)


def _raw_model_text(response: Any, parsed: Any = None) -> str:
    if parsed is not None:
        if hasattr(parsed, "model_dump_json"):
            return parsed.model_dump_json()
        if isinstance(parsed, Mapping):
            return json.dumps(dict(parsed), ensure_ascii=True)
        return str(parsed)
    if isinstance(response, Mapping) and "parsed" in response:
        parsed_value = response.get("parsed")
        if parsed_value is not None:
            return _raw_model_text(response, parsed_value)
    raw = response.get("raw") if isinstance(response, Mapping) and "raw" in response else response
    content = getattr(raw, "content", None)
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(raw, Mapping):
        text = raw.get("content")
        if isinstance(text, str) and text.strip():
            return text
    return str(getattr(raw, "content", "") or raw or "")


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
    shared_budget: ModelOutputRetryBudget | None = None,
) -> tuple[T, Any, List[Dict[str, Any]], ModelOutputRetryTrace]:
    if shared_budget is not None:
        trace = shared_budget.trace
        remaining = shared_budget.remaining_attempt_slots()
        if remaining <= 0:
            shared_budget.raise_if_exhausted()
        budget = max(0, remaining - 1)
    else:
        budget = model_output_max_retries() if max_retries is None else int(max_retries)
        trace = ModelOutputRetryTrace(max_retries=budget)
    conversation = list(messages)
    transport_attempts, transport_observer = llm_retry_observer()
    last_response: Any = None
    last_parsed: T | None = None

    def _model_output_parse_error(exc: BaseException) -> ModelOutputInvalid | None:
        if isinstance(exc, ModelOutputInvalid):
            return exc
        if isinstance(exc, (ValidationError, JSONDecodeError)):
            return ModelOutputInvalid(str(exc))
        return None

    def _record_parse_failure(exc: BaseException, *, response: Any, attempt_index: int) -> bool:
        nonlocal conversation
        model_exc = _model_output_parse_error(exc)
        if model_exc is None:
            raise exc
        errors = [str(model_exc)]
        full_text = _raw_model_text(response)
        trace.record(
            ModelOutputAttempt(
                attempt=attempt_index + 1,
                validation_errors=tuple(errors),
                output_preview=full_text,
            )
        )
        if attempt_index >= budget:
            return False
        assistant_reply = _assistant_reply_message(response)
        feedback = HumanMessage(
            content=feedback_prefix
            + format_validation_feedback(errors)
            + "\n\nReturn only the corrected output that satisfies the contract."
        )
        conversation = [*conversation, *([assistant_reply] if assistant_reply is not None else []), feedback]
        return True

    for attempt_index in range(budget + 1):
        try:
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
        except (ModelOutputInvalid, ValidationError) as exc:
            model_exc = _model_output_parse_error(exc)
            if model_exc is None:
                raise exc
            if not _record_parse_failure(model_exc, response=last_response or {}, attempt_index=attempt_index):
                break
            continue
        last_response = response
        try:
            parsed = parse(response)
        except _MODEL_OUTPUT_PARSE_ERRORS as exc:
            model_exc = _model_output_parse_error(exc)
            if model_exc is None:
                raise exc
            if not _record_parse_failure(model_exc, response=response, attempt_index=attempt_index):
                break
            continue

        last_parsed = parsed
        errors = validate(parsed)
        if not errors:
            return parsed, response, transport_attempts, trace

        full_text = _raw_model_text(response, parsed)
        trace.record(
            ModelOutputAttempt(
                attempt=attempt_index + 1,
                validation_errors=tuple(errors),
                output_preview=full_text,
            )
        )
        if attempt_index >= budget:
            break
        assistant_reply = _assistant_reply_message(response, parsed_preview=full_text)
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
