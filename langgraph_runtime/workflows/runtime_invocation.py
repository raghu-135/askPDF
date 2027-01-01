from __future__ import annotations

import json
import inspect
import logging
import time
from uuid import uuid4
from typing import Any, Callable, Dict, List, Mapping, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp
from pydantic import ValidationError

from langgraph_runtime.agent.tool_registry import get_tool_contract_id, validate_tool_call_allowed
from langgraph_runtime.agent.tool_contract import normalize_tool_result
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_invalid import ModelOutputInvalid
from runtime_protocol.tool_contract import ToolError, ToolResult, ToolTrace
from langgraph_runtime.workflows.enums import NodeEventStatus
from langgraph_runtime.workflows.cancellation import ChatRunCancellationRequested, raise_if_chat_run_cancelled
from langgraph_runtime.workflows.corrective_contracts import CORRECTIVE_WORKFLOW_ID, corrective_memory_recall_allowed
from langgraph_runtime.workflows.events import append_node_event, append_tool_event
from langgraph_runtime.workflows.evidence import state_evidence_refs
from langgraph_runtime.workflows.node_catalog import node_type_capabilities
from runtime_protocol.provider_usage import usage_with_provider_cost

from langgraph_runtime.workflows.state import (
    RouterRagState,
    runtime_node_capabilities,
    runtime_node_id,
    runtime_node_type,
    runtime_visit_index,
)
from runtime_protocol.trace import compact_preview
from langgraph_runtime.models.retry import invoke_with_retry
from runtime_protocol.mcp_tool_errors import TOOL_ARGUMENTS_INVALID, tool_arguments_invalid_error
from runtime_protocol.model_output_retry import is_tool_argument_validation_error, tool_argument_validation_code
from runtime_protocol.model_errors import (
    CONTEXT_LENGTH_EXCEEDED,
    classify_model_exception,
    output_was_truncated,
)
from langgraph_runtime.time_utils import iso_utc_z, utc_now
from langgraph_runtime.mcp_client import create_mcp_langchain_tool
from langgraph_runtime.mcp_client import MCPUnavailableError
from runtime_protocol.evidence import evidence_event_fields

logger = logging.getLogger(__name__)


async def _emit_progress_event(
    config: RunnableConfig,
    kind: str,
    payload: Dict[str, Any],
) -> None:
    sink = ((config or {}).get("configurable") or {}).get("execution_event_sink")
    if sink is None or not hasattr(sink, "emit"):
        return
    result = sink.emit(kind, payload)
    if inspect.isawaitable(result):
        await result


def _progress_context(config: RunnableConfig, *, state: Mapping[str, Any], node: str) -> Dict[str, Any]:
    configurable = (config or {}).get("configurable") or {}
    parent_id = configurable.get("parent_id") or configurable.get("parent_subagent_id")
    subagent_id = configurable.get("subagent_id") or state.get("subagent_run_id")
    return {
        "operation_id": runtime_node_id(config, node),
        "operation_type": runtime_node_type(config, node),
        "visit_index": runtime_visit_index(config) or 1,
        **({"parent_id": str(parent_id)} if parent_id else {}),
        **({"subagent_id": str(subagent_id)} if subagent_id else {}),
        "attempt": int(configurable.get("attempt") or state.get("task_attempt") or 1),
    }


def _usage_summary(response: Any) -> Dict[str, Any]:
    if isinstance(response, Mapping) and response.get("raw") is not None:
        response = response.get("raw")
    candidates = [getattr(response, "usage_metadata", None)]
    metadata = getattr(response, "response_metadata", None)
    if isinstance(metadata, dict):
        candidates.extend([metadata.get("token_usage"), metadata.get("usage")])
    usage: Dict[str, Any] = {}
    key_map = {
        "input_tokens": "prompt_tokens",
        "prompt_tokens": "prompt_tokens",
        "output_tokens": "completion_tokens",
        "completion_tokens": "completion_tokens",
        "total_tokens": "total_tokens",
    }
    for candidate in candidates:
        if isinstance(candidate, dict):
            for source, target in key_map.items():
                value = candidate.get(source)
                if isinstance(value, (int, float)) and target not in usage:
                    usage[target] = int(value)
            continue
        if candidate is None:
            continue
        for source, target in key_map.items():
            value = getattr(candidate, source, None)
            if isinstance(value, (int, float)) and target not in usage:
                usage[target] = int(value)
    if isinstance(metadata, dict):
        usage = usage_with_provider_cost(usage, response_metadata=metadata)
    return usage


def append_event(
    state: RouterRagState,
    node: str,
    data: Optional[Dict[str, Any]] = None,
    *,
    started: Optional[float] = None,
    config: Optional[RunnableConfig] = None,
) -> List[Dict[str, Any]]:
    return append_node_event(
        state,
        node,
        data,
        started=started,
        config=config,
        runtime_node_id=runtime_node_id,
        runtime_node_type=runtime_node_type,
        runtime_visit_index=runtime_visit_index,
        utc_now=utc_now,
        iso_utc_z=iso_utc_z,
    )


def append_tool_event_for_node(
    state: RouterRagState,
    payload: Dict[str, Any],
    *,
    tool_input: Any = None,
    config: Optional[RunnableConfig] = None,
) -> List[Dict[str, Any]]:
    return append_tool_event(
        state,
        payload,
        tool_input=tool_input,
        config=config,
        runtime_node_type=runtime_node_type,
        runtime_visit_index=runtime_visit_index,
    )


def error_summary(exc: Exception, *, code: str) -> Dict[str, Any]:
    if isinstance(exc, MCPUnavailableError):
        return {**exc.as_dict(), "workflow_error_code": code}
    classified = classify_model_exception(exc)
    resolved_code = str(classified.get("code") or code)
    if resolved_code == CONTEXT_LENGTH_EXCEEDED:
        logger.error(
            "LLM context length exceeded | code=%s type=%s",
            resolved_code,
            type(exc).__name__,
        )
    retryable = bool(classified.get("retryable", False))
    payload = {
        "code": resolved_code,
        "type": type(exc).__name__,
        "message": compact_preview(str(exc), limit=700),
        "raw_message": compact_preview(str(exc), limit=700),
        "retryable": retryable,
    }
    if classified.get("http_status_code") is not None:
        payload["http_status_code"] = classified["http_status_code"]
    return payload


def append_failed_node_event(
    state: RouterRagState,
    config: RunnableConfig,
    node: str,
    started: float,
    exc: Exception,
    *,
    data: Optional[Dict[str, Any]] = None,
) -> None:
    payload = {
        "status": NodeEventStatus.FAILED.value,
        "error": error_summary(exc, code=f"{node}_failed"),
        "input_preview": {"question": compact_preview(state.get("question"))},
        **(data or {}),
    }
    append_event(state, node, payload, started=started, config=config)


async def invoke_llm_for_node(
    func: Callable[..., Any],
    messages: List[Any],
    *,
    state: RouterRagState,
    config: RunnableConfig,
    node: str,
    started: float,
    retry_observer: Callable[[Dict[str, Any]], None],
    retry_attempts: List[Dict[str, Any]],
    model_name: Optional[str],
    failure_data: Optional[Dict[str, Any]] = None,
) -> Any:
    invocation_id = f"llm:{uuid4().hex}"
    progress = {
        "invocation_id": invocation_id,
        "model_name": model_name,
        "status": "started",
        **_progress_context(config, state=state, node=node),
    }
    await _emit_progress_event(config, "llm.started", progress)
    try:
        response = await invoke_with_retry(func, messages, retry_observer=retry_observer)
        # Keep a response that won the cancellation race. Its usage and output
        # must be recorded before the next node boundary checks cancellation.
        trace_recorder = ((config or {}).get("configurable") or {}).get("trace_recorder")
        if trace_recorder is not None and hasattr(trace_recorder, "record_llm_detail"):
            trace_recorder.record_llm_detail(
                node_id=runtime_node_id(config, node),
                node_type=runtime_node_type(config, node),
                visit_index=runtime_visit_index(config) or 1,
                messages=messages,
                response=response,
            )
        llm_meta = llm_result_metadata(response, model_name=model_name, retry_attempts=retry_attempts)
        usage = _usage_summary(response)
        token_counts = llm_meta.get("token_counts") if isinstance(llm_meta, Mapping) else {}
        if isinstance(token_counts, Mapping) and not usage.get("total_tokens"):
            usage = {
                "prompt_tokens": int(token_counts.get("prompt") or token_counts.get("prompt_tokens") or 0),
                "completion_tokens": int(token_counts.get("completion") or token_counts.get("completion_tokens") or 0),
                "total_tokens": int(token_counts.get("total") or token_counts.get("total_tokens") or 0),
            }
        completed_payload = {
            **progress,
            "status": "completed",
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            "response_chars": len(str(getattr(response, "content", "") or "")),
            "usage": usage,
            "retry_count": len(retry_attempts),
        }
        if llm_meta.get("output_truncated"):
            completed_payload["output_truncated"] = True
        await _emit_progress_event(config, "llm.completed", completed_payload)
        return response
    except (ChatRunCancellationRequested, GraphBubbleUp):
        raise
    except ModelOutputInvalid:
        raise
    except Exception as exc:
        await _emit_progress_event(config, "llm.failed", {
            **progress,
            "status": "failed",
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            "error": error_summary(exc, code=f"{node}_llm_failed"),
            "retry_count": len(retry_attempts),
        })
        llm_failure = {
            "llm_result_summary": {
                "llm": {
                    "model_name": model_name,
                    "retry_count": len(retry_attempts),
                    "retry_attempts": retry_attempts,
                }
            }
        }
        append_failed_node_event(
            state,
            config,
            node,
            started,
            exc,
            data={**(failure_data or {}), **llm_failure},
        )
        raise


async def invoke_tool_for_node(
    tool_name: str,
    tool_input: Any,
    *,
    state: RouterRagState,
    config: RunnableConfig,
    node: str,
    started: float,
) -> Any:
    configurable = (config or {}).get("configurable") or {}
    tool_call_id = str(configurable.get("tool_call_id") or f"tool:{uuid4().hex}")
    progress = {
        "tool_call_id": tool_call_id,
        "tool_name": tool_name,
        "status": "started",
        **_progress_context(config, state=state, node=node),
    }
    try:
        cancellation_checker = ((config or {}).get("configurable") or {}).get("cancellation_checker")
        await raise_if_chat_run_cancelled(cancellation_checker, state)
        if (
            state.get("workflow_id") == CORRECTIVE_WORKFLOW_ID
            and runtime_node_type(config, node) == "durable_memory_worker"
            and not corrective_memory_recall_allowed(state)
        ):
            raise PermissionError("corrective durable-memory retrieval has no policy-readable scope")
        executor = resolve_tool_executor(
            tool_name,
            caller_node=node,
            config=config,
        )
        await _emit_progress_event(config, "tool.started", progress)
        result = await executor.ainvoke(tool_input, config=config)
        normalized_result = normalize_tool_result(result, tool_name=tool_name, config=config)
        normalized_result["trace"]["tool_call_id"] = tool_call_id
        tool_ok = bool(normalized_result.get("ok", True))
        await _emit_progress_event(config, "tool.completed" if tool_ok else "tool.failed", {
            **progress,
            "status": "completed" if tool_ok else "failed",
            "ok": tool_ok,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            **evidence_event_fields(normalized_result),
        })
        return normalized_result
    except (ChatRunCancellationRequested, GraphBubbleUp):
        raise
    except ValidationError as exc:
        exc = tool_arguments_invalid_error(exc, tool_name=tool_name)
        failure = error_summary(exc, code=str(exc.code or TOOL_ARGUMENTS_INVALID))
        await _emit_progress_event(config, "tool.failed", {
            **progress,
            "status": "failed",
            "ok": False,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            "error": failure,
        })
        message = str(exc.safe_message or failure.get("message") or exc)
        return ToolResult(
            ok=False,
            content=message,
            error=ToolError(code=str(exc.code or TOOL_ARGUMENTS_INVALID), message=message, retryable=True),
            trace=ToolTrace(tool_name=tool_name, tool_call_id=tool_call_id),
        ).to_payload()
    except Exception as exc:
        failure = error_summary(exc, code=f"{tool_name}_failed")
        await _emit_progress_event(config, "tool.failed", {
            **progress,
            "status": "failed",
            "ok": False,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            "error": failure,
        })
        if is_tool_argument_validation_error(exc):
            code = tool_argument_validation_code(
                exc,
                default=str(getattr(exc, "code", None) or failure.get("code") or TOOL_ARGUMENTS_INVALID),
            )
            message = str(
                getattr(exc, "safe_message", None) or failure.get("message") or exc
            )
            return ToolResult(
                ok=False,
                content=message,
                error=ToolError(code=code, message=message, retryable=True),
                trace=ToolTrace(tool_name=tool_name, tool_call_id=tool_call_id),
            ).to_payload()
        append_failed_node_event(
            state,
            config,
            node,
            started,
            exc,
            data={"input_preview": {"tool_name": tool_name}},
        )
        raise


def resolve_tool_executor(
    tool_name: str,
    *,
    caller_node: str,
    config: RunnableConfig,
) -> Any:
    """Resolve every first-party workflow tool through the MCP boundary."""
    del caller_node, config
    if not tool_name:
        raise ValueError("MCP tool name is required")
    return create_mcp_langchain_tool(tool_name, checkpointed=True)


def tool_config(state: RouterRagState, config: RunnableConfig, *, caller_node: str, tool_name: str) -> RunnableConfig:
    caller_node_id = runtime_node_id(config, caller_node)
    caller_node_type = runtime_node_type(config, caller_node)
    caller_capabilities = runtime_node_capabilities(config) or node_type_capabilities(caller_node_type)
    validate_tool_call_allowed(
        tool_name,
        caller_node_id,
        caller_node_type=caller_node_type,
        caller_capabilities=caller_capabilities,
    )
    contract_id = get_tool_contract_id(tool_name)
    allowed_tool_ids = state.get("allowed_tool_ids")
    if not isinstance(allowed_tool_ids, list) or contract_id not in allowed_tool_ids:
        raise ValueError(
            f"Tool {tool_name} with contract ID {contract_id} is not enabled for this agent run"
        )
    updated = dict(config or {})
    configurable = dict(updated.get("configurable") or {})
    metadata = dict(updated.get("metadata") or {})
    tool_call_id = (
        configurable.get("tool_call_id")
        or metadata.get("tool_call_id")
        or f"{caller_node_id}:{tool_name}:{uuid4().hex}"
    )
    cancellation_scope_id = (
        configurable.get("cancellation_scope_id")
        or metadata.get("cancellation_scope_id")
        or state.get("agent_run_id")
        or uuid4().hex
    )
    configurable.update(
        {
            "agent_run_id": state.get("agent_run_id"),
            "caller_node": caller_node_id,
            "caller_node_type": caller_node_type,
            "caller_capabilities": caller_capabilities,
            "route": state.get("route"),
            "tool_name": tool_name,
            "tool_call_id": tool_call_id,
            "cancellation_scope_id": cancellation_scope_id,
        }
    )
    if caller_node_type == "durable_memory_worker":
        bundle = state.get("pre_fetch_bundle") or {}
        configurable.update({
            "prefetched_durable_memories": bundle.get("durable_memories") or [],
            "prefetched_durable_memory_scopes": bundle.get("durable_memory_scopes") or [],
            "prefetched_durable_memory_scope_policy": bundle.get("durable_memory_scope_policy") or {},
            "prefetched_durable_memory_debug": bundle.get("durable_memory_retrieval_debug") or {},
            "prefetched_durable_memory_query_vector": bundle.get("_shared_query_vector"),
        })
    updated["configurable"] = configurable
    metadata.update(
        {
            "agent_run_id": state.get("agent_run_id"),
            "caller_node": caller_node_id,
            "caller_node_type": caller_node_type,
            "caller_capabilities": caller_capabilities,
            "route": state.get("route"),
            "tool_name": tool_name,
            "tool_call_id": tool_call_id,
            "cancellation_scope_id": cancellation_scope_id,
        }
    )
    updated["metadata"] = metadata
    return updated


def tool_config_for_node(
    state: RouterRagState,
    config: RunnableConfig,
    *,
    caller_node: str,
    tool_name: str,
    started: float,
) -> RunnableConfig:
    try:
        return tool_config(state, config, caller_node=caller_node, tool_name=tool_name)
    except Exception as exc:
        append_failed_node_event(
            state,
            config,
            caller_node,
            started,
            exc,
            data={"input_preview": {"tool_name": tool_name}},
        )
        raise


def log_node_end(
    state: RouterRagState,
    node: str,
    started: float,
    data: Optional[Dict[str, Any]] = None,
) -> None:
    payload = data or {}
    logger.info(
        "Agent workflow node completed | run_id=%s thread_id=%s node=%s elapsed_ms=%.1f route=%s evidence_chars=%s document_sources=%s web_sources=%s used_chat_ids=%s",
        state.get("agent_run_id"),
        state.get("thread_id"),
        node,
        (time.perf_counter() - started) * 1000,
        payload.get("route", state.get("route")),
        payload.get("evidence_chars", len(str(state.get("evidence") or ""))),
        payload.get("document_source_count", len(state.get("document_sources") or [])),
        payload.get("web_source_count", len(state.get("web_sources") or [])),
        payload.get("used_chat_id_count", len(state.get("used_chat_ids") or [])),
    )


def safe_json_object(raw: str) -> Dict[str, Any]:
    """Parse a JSON object from a string; never extract JSON from surrounding prose."""
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    return parsed


def first_int(*values: Any) -> Optional[int]:
    for value in values:
        if value in (None, ""):
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def llm_result_metadata(
    response: Any,
    *,
    model_name: Optional[str] = None,
    normalized_response: Optional[Dict[str, Any]] = None,
    retry_attempts: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    usage = getattr(response, "usage_metadata", None)
    usage = usage if isinstance(usage, dict) else {}
    response_metadata = getattr(response, "response_metadata", None)
    response_metadata = response_metadata if isinstance(response_metadata, dict) else {}
    token_usage = response_metadata.get("token_usage") if isinstance(response_metadata.get("token_usage"), dict) else {}
    output_tokens_details = token_usage.get("completion_tokens_details") if isinstance(token_usage.get("completion_tokens_details"), dict) else {}
    input_tokens_details = token_usage.get("prompt_tokens_details") if isinstance(token_usage.get("prompt_tokens_details"), dict) else {}
    content = getattr(response, "content", "")
    content_text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=True) if content else ""
    normalized = normalized_response if isinstance(normalized_response, dict) else {}
    reasoning = str(normalized.get("reasoning") or "")

    token_counts = {
        "prompt": first_int(usage.get("input_tokens"), token_usage.get("prompt_tokens")),
        "completion": first_int(usage.get("output_tokens"), token_usage.get("completion_tokens")),
        "total": first_int(usage.get("total_tokens"), token_usage.get("total_tokens")),
        "reasoning": first_int(
            usage.get("reasoning_tokens"),
            token_usage.get("reasoning_tokens"),
            output_tokens_details.get("reasoning_tokens"),
        ),
        "cached": first_int(
            usage.get("cached_tokens"),
            token_usage.get("cached_tokens"),
            input_tokens_details.get("cached_tokens"),
        ),
    }
    token_counts = {key: value for key, value in token_counts.items() if value is not None}
    provider_cost = usage_with_provider_cost(token_usage, response_metadata=response_metadata).get("cost")

    finish_reason = response_metadata.get("finish_reason") or token_usage.get("finish_reason")
    if finish_reason is None:
        choices = response_metadata.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get("finish_reason")
    summary = {
        "model_name": model_name or response_metadata.get("model_name") or response_metadata.get("model"),
        "response_chars": len(content_text),
        "token_counts": token_counts,
        "retry_count": len(retry_attempts or []),
        "retry_attempts": retry_attempts or [],
        "reasoning_available": normalized.get("reasoning_available"),
        "reasoning_format": normalized.get("reasoning_format"),
        "reasoning_chars": len(reasoning) if reasoning else None,
        "reasoning_preview": compact_preview(reasoning, limit=1800) if reasoning else None,
        "finish_reason": finish_reason,
        "output_truncated": True if output_was_truncated(finish_reason) else None,
        "provider_cost_usd": float(provider_cost) if provider_cost is not None else None,
    }
    return {key: value for key, value in summary.items() if value not in (None, "", {}, [])}


def llm_retry_observer() -> tuple[List[Dict[str, Any]], Callable[[Dict[str, Any]], None]]:
    attempts: List[Dict[str, Any]] = []

    def observe(event: Dict[str, Any]) -> None:
        attempts.append(dict(event))

    return attempts, observe


def should_skip_worker(state: RouterRagState, worker_node: str) -> bool:
    plan = state.get("execution_plan")
    if not isinstance(plan, list):
        return False
    return worker_node not in plan


def skipped_worker_update(
    state: RouterRagState,
    config: RunnableConfig,
    worker_node: str,
    started: float,
    reason: str,
) -> Dict[str, Any]:
    data = {
        "status": NodeEventStatus.SKIPPED.value,
        "skipped": True,
        "skip_reason": reason,
        "input_preview": {"question": compact_preview(state.get("question"))},
        "input_refs": state_evidence_refs(state),
        "output_refs": state_evidence_refs(state),
    }
    log_node_end(state, worker_node, started, data)
    return {"node_events": append_event(state, worker_node, data, started=started, config=config)}

