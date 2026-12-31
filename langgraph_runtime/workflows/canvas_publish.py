"""Answer-node MCP emit for research_canvas. Evidence workers stay query-only."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, Dict, List, Mapping

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphBubbleUp

from langgraph_runtime.agent.canvas_v2_authoring import (
    canvas_emit_enabled,
    canvas_publish_synthesis_enabled,
)
from langgraph_runtime.workflows.canvas_citation_menu import (
    citation_catalog_from_state,
    citation_menu_from_state,
)
from langgraph_runtime.agent.reasoning import normalize_ai_response
from langgraph_runtime.agent.tool_contract import normalize_tool_result
from langgraph_runtime.mcp_client import create_mcp_langchain_tool
from langgraph_runtime.workflows.cancellation import ChatRunCancellationRequested
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_invalid import ModelOutputInvalid
from runtime_protocol.canvas_reference import extract_canvas_references
from langgraph_runtime.workflows.enums import ToolName
from langgraph_runtime.workflows.model_output_loop import invoke_with_model_output_validation
from langgraph_runtime.workflows.runtime_invocation import (
    append_tool_event_for_node,
    invoke_llm_for_node,
    invoke_tool_for_node,
    llm_result_metadata,
    llm_retry_observer,
    tool_config_for_node,
)

_PUBLISH_TOOL = ToolName.PUBLISH_CANVAS.value
_DRAFT_ERROR_CODES = frozenset({
    "invalid_canvas",
    "research_canvas_invalid_request",
    "research_canvas_missing_citations",
    "research_canvas_invalid_spec",
})


def _raise_canvas_publish_tool_failure(*, error_code: str, message: str) -> None:
    if error_code in _DRAFT_ERROR_CODES:
        raise ModelOutputInvalid(message or error_code)
    raise AgentRuntimeError(
        error_code or "research_canvas_publish_failed",
        message or "research_canvas publish failed",
        retryable=False,
    )

_CANVAS_ARTIFACT_ID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)
_FILE_HASH_RE = re.compile(r"^[0-9a-f]{32}$", re.IGNORECASE)


def resolve_supersedes_id_from_state(state: Mapping[str, Any], explicit: Any) -> str | None:
    sanitized = sanitize_supersedes_id_for_publish(explicit)
    if sanitized:
        return sanitized
    question = str(state.get("question") or state.get("user_message") or "").strip()
    refs = extract_canvas_references(question)
    return sanitize_supersedes_id_for_publish(refs[-1]) if refs else None


def sanitize_supersedes_id_for_publish(value: Any) -> str | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    if _FILE_HASH_RE.fullmatch(raw):
        return None
    if not _CANVAS_ARTIFACT_ID_RE.fullmatch(raw):
        return None
    return raw


class CanvasDraftNormalizeError(ModelOutputInvalid):
    """Raised when research_canvas create arguments are incomplete."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def _json_ready_claim(claim: Any) -> dict[str, Any]:
    if hasattr(claim, "model_dump"):
        return claim.model_dump(mode="json", exclude_none=True)
    if isinstance(claim, Mapping):
        return dict(claim)
    raise CanvasDraftNormalizeError("each claim must be an object with text and source_ids")


def prepare_research_canvas_create_input(
    args: Mapping[str, Any],
    *,
    state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    operation = str(args.get("operation") or "create").strip().lower()
    if operation not in {"create", "rewrite"}:
        raise CanvasDraftNormalizeError("only create and rewrite are supported during synthesis")
    title = str(args.get("title") or "").strip()
    source = str(args.get("source") or "").strip()
    if operation == "create" and not title:
        raise CanvasDraftNormalizeError("title is required")
    if not source:
        raise CanvasDraftNormalizeError("source is required")
    payload: dict[str, Any] = {
        "operation": operation,
        "title": title or "Research canvas",
        "source": source,
    }
    fmt = args.get("format")
    if isinstance(fmt, str) and fmt.strip().lower() in {"mdx", "tsx"}:
        payload["format"] = fmt.strip().lower()
    allowed = args.get("allowed_cite_ids")
    if isinstance(allowed, list) and allowed:
        payload["allowed_cite_ids"] = [str(item) for item in allowed if item]
    catalog = args.get("citation_catalog")
    if isinstance(catalog, Mapping) and catalog:
        payload["citation_catalog"] = {str(k): dict(v) for k, v in catalog.items() if isinstance(v, Mapping)}
    elif state is not None:
        auto_catalog = citation_catalog_from_state(state)
        if auto_catalog:
            payload["citation_catalog"] = auto_catalog
        menu_ids = [str(item.get("source_id")) for item in citation_menu_from_state(state) if item.get("source_id")]
        if menu_ids and "allowed_cite_ids" not in payload:
            payload["allowed_cite_ids"] = menu_ids
    if operation == "rewrite":
        canvas_id = str(args.get("canvas_id") or "").strip()
        if not canvas_id:
            raise CanvasDraftNormalizeError("rewrite requires canvas_id")
        payload["canvas_id"] = canvas_id
    return payload


def validate_canvas_draft_tool_input(tool_input: Mapping[str, Any]) -> list[str]:
    """Return canvas validation errors for model-output retry feedback."""

    from runtime_protocol.canvas_v2_validate import validate_canvas_source

    allowed = {str(value).lower() for value in tool_input.get("allowed_cite_ids") or [] if str(value).strip()}
    fmt = str(tool_input.get("format") or "").strip().lower()
    if fmt not in {"mdx", "tsx"}:
        return [f"canvas format must be mdx or tsx, got {fmt!r}"]
    source = str(tool_input.get("source") or "")
    if not source.strip():
        return ["canvas source is required"]
    result = validate_canvas_source(format=fmt, source=source, allowed_cite_ids=allowed)
    if result.ok:
        return []
    return [str(item) for item in result.errors if str(item).strip()]


def apply_canvas_publish_identity(
    tool_input: dict[str, Any],
    state: Mapping[str, Any],
    explicit_supersedes: Any = None,
) -> dict[str, Any]:
    """Attach sanitized supersedes_id and a run-scoped idempotency key."""

    sanitized_supersedes = resolve_supersedes_id_from_state(state, explicit_supersedes)
    if sanitized_supersedes:
        tool_input["supersedes_id"] = sanitized_supersedes
    else:
        tool_input.pop("supersedes_id", None)
    key = canvas_idempotency_key(state, supersedes_id=sanitized_supersedes)
    if key:
        tool_input["idempotency_key"] = key
    return tool_input


def canvas_idempotency_key(state: Mapping[str, Any], *, supersedes_id: str | None = None) -> str:
    run_id = str(state.get("agent_run_id") or state.get("run_id") or "").strip()
    if not run_id:
        return ""
    suffix = str(supersedes_id or "").strip() or "create"
    return f"research_canvas:{run_id}:{suffix}"


def _tool_calls(response: Any) -> list[dict[str, Any]]:
    calls = getattr(response, "tool_calls", None) or []
    return [dict(call) for call in calls if str(call.get("name") or "") == _PUBLISH_TOOL]


def _tool_call_args(call: Mapping[str, Any]) -> dict[str, Any]:
    raw = call.get("args")
    if isinstance(raw, Mapping):
        return dict(raw)
    parsed = _parse_json_object(raw)
    return dict(parsed) if isinstance(parsed, Mapping) else {}


def _parse_json_object(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return value
    return parsed


def _tool_ok(result: Mapping[str, Any]) -> bool:
    if result.get("error"):
        return False
    return bool(result.get("ok", True))


def _tool_message_body(result: Mapping[str, Any]) -> str:
    content = result.get("content")
    if content:
        return str(content)
    error = result.get("error")
    if isinstance(error, Mapping):
        return json.dumps(error, ensure_ascii=True)
    return json.dumps({"ok": _tool_ok(result)}, ensure_ascii=True)


async def synthesize_with_canvas_publish(
    llm: Any,
    messages: List[Any],
    *,
    state: Mapping[str, Any],
    config: RunnableConfig,
    node: str,
    started: float,
    failure_data: Dict[str, Any] | None = None,
    consume_usage: Callable[..., Awaitable[Any] | Any] | None = None,
    bind_publish_tools: bool | None = None,
) -> Dict[str, Any]:
    """Invoke the answer LLM, optionally binding publish_canvas for one persist."""

    retry_attempts, retry_observer = llm_retry_observer()
    tools_requested = canvas_publish_synthesis_enabled(state) if bind_publish_tools is None else bind_publish_tools
    emit_enabled = tools_requested and hasattr(llm, "bind_tools")
    published = False
    publish_calls = 0
    model_calls = 0
    model_tokens = 0
    last_publish_error: str | None = None
    last_response: Any = None
    bound = llm.bind_tools([create_mcp_langchain_tool(_PUBLISH_TOOL)]) if emit_enabled else llm

    async def _meter(**usage: int) -> None:
        if consume_usage is None:
            return
        result = consume_usage(**usage)
        if hasattr(result, "__await__"):
            await result

    async def _invoke_turn(lc_messages: List[Any]) -> Dict[str, Any]:
        nonlocal last_response, model_calls, model_tokens, publish_calls, published, last_publish_error
        model = llm if (published or not emit_enabled) else bound
        last_response = await invoke_llm_for_node(
            model.ainvoke,
            lc_messages,
            state=state,
            config=config,
            node=node,
            started=started,
            retry_observer=retry_observer,
            retry_attempts=retry_attempts,
            model_name=state.get("llm_model"),
            failure_data=failure_data,
        )
        model_calls += 1
        metadata = llm_result_metadata(last_response, model_name=state.get("llm_model"), retry_attempts=retry_attempts)
        token_counts = metadata.get("token_counts") if isinstance(metadata.get("token_counts"), dict) else {}
        tokens = int(token_counts.get("total") or 0)
        model_tokens += tokens
        await _meter(model_calls=1, model_tokens=tokens)
        turn_publish_error: str | None = None
        calls = _tool_calls(last_response) if emit_enabled else []
        if emit_enabled and calls and not published:
            for call in calls:
                call_id = str(call.get("id") or f"{node}:{_PUBLISH_TOOL}")
                args = _tool_call_args(call)
                publish_calls += 1
                await _meter(tool_calls=1)
                tool_started = time.perf_counter()
                tool_runtime = tool_config_for_node(
                    state, config, caller_node=node, tool_name=_PUBLISH_TOOL, started=tool_started
                )
                try:
                    tool_input = prepare_research_canvas_create_input(args, state=state)
                except CanvasDraftNormalizeError as exc:
                    raise ModelOutputInvalid(exc.message) from exc
                apply_canvas_publish_identity(tool_input, state, args.get("supersedes_id"))
                try:
                    raw = await invoke_tool_for_node(
                        _PUBLISH_TOOL,
                        tool_input,
                        state=state,
                        config=tool_runtime,
                        node=node,
                        started=tool_started,
                    )
                    normalized_tool = normalize_tool_result(raw, tool_name=_PUBLISH_TOOL, config=tool_runtime)
                except (ChatRunCancellationRequested, GraphBubbleUp):
                    raise
                append_tool_event_for_node(
                    state,
                    {**normalized_tool, "tool_name": _PUBLISH_TOOL, "caller_node": node},
                    tool_input=tool_input,
                    config=tool_runtime,
                )
                if _tool_ok(normalized_tool):
                    published = True
                    break
                error_code = str((normalized_tool.get("error") or {}).get("code") or "")
                turn_publish_error = str(
                    (normalized_tool.get("error") or {}).get("message")
                    or normalized_tool.get("content")
                    or _tool_message_body(normalized_tool)
                )
                last_publish_error = turn_publish_error
                _raise_canvas_publish_tool_failure(
                    error_code=error_code,
                    message=turn_publish_error or error_code or "research_canvas publish failed",
                )
        normalized_ai = normalize_ai_response(last_response)
        return {
            "response": last_response,
            "published": published,
            "publish_calls": publish_calls,
            "publish_error": turn_publish_error or last_publish_error,
            "normalized": normalized_ai,
        }

    def _parse_turn(result: Any) -> Dict[str, Any]:
        if isinstance(result, Mapping):
            return dict(result)
        raise ModelOutputInvalid("canvas synthesis must return an object")

    from langgraph_runtime.workflows.enums import WorkflowNodeType

    _ANSWER_REQUIRED_NODES = frozenset({
        WorkflowNodeType.SYNTHESIZER.value,
        WorkflowNodeType.ANSWER_REVISER.value,
        WorkflowNodeType.DIRECT_ANSWER.value,
    })

    def _validate_turn(result: Mapping[str, Any]) -> list[str]:
        errors: list[str] = []
        normalized_ai = result.get("normalized") if isinstance(result.get("normalized"), Mapping) else {}
        answer_text = str((normalized_ai or {}).get("answer") or "").strip()
        if (
            str(node or "").strip().lower() in _ANSWER_REQUIRED_NODES
            and not answer_text
            and not (emit_enabled and result.get("published"))
        ):
            errors.append("The answer synthesizer returned no user-facing content.")
        if emit_enabled and int(result.get("publish_calls") or 0) > 0 and not result.get("published"):
            message = str(result.get("publish_error") or "").strip()
            errors.append(message or "research_canvas publish did not succeed")
        return errors

    bundle, last_response, retry_attempts, _trace = await invoke_with_model_output_validation(
        state=state,
        config=config,
        node=node,
        started=started,
        messages=list(messages),
        invoke=_invoke_turn,
        parse=_parse_turn,
        validate=_validate_turn,
        model_name=state.get("llm_model"),
        failure_data=failure_data,
    )
    normalized = bundle["normalized"]
    published = bool(bundle.get("published"))
    publish_calls = int(bundle.get("publish_calls") or 0)
    last_publish_error = bundle.get("publish_error")

    answer = str(normalized["answer"] or "").strip()
    if emit_enabled and publish_calls > 0 and not published:
        notice = "The research canvas could not be published for this answer."
        if last_publish_error:
            notice = f"{notice} {last_publish_error}"
        answer = f"{answer}\n\n{notice}".strip() if answer else notice
    metadata = llm_result_metadata(last_response, model_name=state.get("llm_model"), retry_attempts=retry_attempts)
    return {
        "answer": answer,
        "response": last_response,
        "published": published,
        "reasoning": normalized["reasoning"],
        "reasoning_available": normalized["reasoning_available"],
        "reasoning_format": normalized["reasoning_format"],
        "retry_attempts": retry_attempts,
        "model_calls": model_calls,
        "model_tokens": model_tokens,
        "publish_tool_calls": publish_calls,
        "response_chars": len(str(answer or "")),
        "content_empty": not str(answer or "").strip(),
        "finish_reason": metadata.get("finish_reason"),
    }


_DRAFT_CAPTURED = "Canvas draft captured for publication after evidence review."


async def synthesize_with_canvas_draft(
    llm: Any,
    messages: List[Any],
    *,
    state: Mapping[str, Any],
    config: RunnableConfig,
    node: str,
    started: float,
    failure_data: Dict[str, Any] | None = None,
    consume_usage: Callable[..., Awaitable[Any] | Any] | None = None,
) -> Dict[str, Any]:
    """Produce a short answer plus a publish_canvas draft without persisting."""

    conversation = list(messages)
    retry_attempts, retry_observer = llm_retry_observer()
    emit_enabled = canvas_emit_enabled(state.get("allowed_tool_ids")) and hasattr(llm, "bind_tools")
    captured_draft: dict[str, Any] | None = None
    model_calls = 0
    model_tokens = 0
    last_response: Any = None
    bound = llm.bind_tools([create_mcp_langchain_tool(_PUBLISH_TOOL)]) if emit_enabled else llm

    async def _meter(**usage: int) -> None:
        if consume_usage is None:
            return
        result = consume_usage(**usage)
        if hasattr(result, "__await__"):
            await result

    async def _invoke_model(model: Any) -> Any:
        nonlocal last_response, model_calls, model_tokens
        last_response = await invoke_llm_for_node(
            model.ainvoke,
            conversation,
            state=state,
            config=config,
            node=node,
            started=started,
            retry_observer=retry_observer,
            retry_attempts=retry_attempts,
            model_name=state.get("llm_model"),
            failure_data=failure_data,
        )
        model_calls += 1
        metadata = llm_result_metadata(last_response, model_name=state.get("llm_model"), retry_attempts=retry_attempts)
        token_counts = metadata.get("token_counts") if isinstance(metadata.get("token_counts"), dict) else {}
        tokens = int(token_counts.get("total") or 0)
        model_tokens += tokens
        await _meter(model_calls=1, model_tokens=tokens)
        return last_response

    model = llm if (not emit_enabled) else bound
    await _invoke_model(model)
    calls = _tool_calls(last_response) if emit_enabled else []
    if emit_enabled and calls:
        conversation.append(last_response)
        for call in calls:
            call_id = str(call.get("id") or f"{node}:{_PUBLISH_TOOL}")
            args = _tool_call_args(call)
            normalized_early = normalize_ai_response(last_response)
            try:
                tool_input = prepare_research_canvas_create_input(args, state=state)
            except CanvasDraftNormalizeError as exc:
                return {
                    "answer": str(normalized_early["answer"] or "").strip(),
                    "response": last_response,
                    "canvas_draft": None,
                    "draft_validation_errors": [exc.message],
                    "reasoning": normalized_early["reasoning"],
                    "reasoning_available": normalized_early["reasoning_available"],
                    "reasoning_format": normalized_early["reasoning_format"],
                    "retry_attempts": retry_attempts,
                    "model_calls": model_calls,
                    "model_tokens": model_tokens,
                }
            draft_errors = validate_canvas_draft_tool_input(tool_input)
            if draft_errors:
                return {
                    "answer": str(normalized_early["answer"] or "").strip(),
                    "response": last_response,
                    "canvas_draft": None,
                    "draft_validation_errors": list(draft_errors),
                    "reasoning": normalized_early["reasoning"],
                    "reasoning_available": normalized_early["reasoning_available"],
                    "reasoning_format": normalized_early["reasoning_format"],
                    "retry_attempts": retry_attempts,
                    "model_calls": model_calls,
                    "model_tokens": model_tokens,
                }
            captured_draft = apply_canvas_publish_identity(
                dict(tool_input),
                state,
                args.get("supersedes_id"),
            )
            conversation.append(ToolMessage(content=_DRAFT_CAPTURED, tool_call_id=call_id))
            break

    normalized = normalize_ai_response(last_response)
    answer = str(normalized["answer"] or "").strip()
    return {
        "answer": answer,
        "response": last_response,
        "canvas_draft": captured_draft,
        "reasoning": normalized["reasoning"],
        "reasoning_available": normalized["reasoning_available"],
        "reasoning_format": normalized["reasoning_format"],
        "retry_attempts": retry_attempts,
        "model_calls": model_calls,
        "model_tokens": model_tokens,
    }


async def publish_deep_research_canvas_draft(
    draft: Mapping[str, Any],
    *,
    state: Mapping[str, Any],
    config: RunnableConfig,
    node: str,
) -> dict[str, Any] | None:
    """Persist a validated deep-research canvas draft via MCP publish_canvas."""

    if not draft:
        return None
    started = time.perf_counter()
    tool_input = apply_canvas_publish_identity(dict(draft), state, draft.get("supersedes_id"))
    tool_runtime = tool_config_for_node(
        state, config, caller_node=node, tool_name=_PUBLISH_TOOL, started=started
    )
    try:
        raw = await invoke_tool_for_node(
            _PUBLISH_TOOL,
            tool_input,
            state=state,
            config=tool_runtime,
            node=node,
            started=started,
        )
        normalized = normalize_tool_result(raw, tool_name=_PUBLISH_TOOL, config=tool_runtime)
    except (ChatRunCancellationRequested, GraphBubbleUp):
        raise
    except Exception as exc:
        normalized = {"ok": False, "error": {"message": str(exc)}}
    append_tool_event_for_node(
        state,
        {**normalized, "tool_name": _PUBLISH_TOOL, "caller_node": node},
        tool_input=tool_input,
        config=tool_runtime,
    )
    if not _tool_ok(normalized):
        error = normalized.get("error") if isinstance(normalized.get("error"), Mapping) else {}
        return {
            "ok": False,
            "error": {
                "code": str(error.get("code") or "publish_canvas_failed"),
                "message": str(error.get("message") or normalized.get("content") or "publish_canvas failed"),
            },
        }
    artifacts = normalized.get("artifacts") if isinstance(normalized.get("artifacts"), Mapping) else {}
    canvas = artifacts.get("canvas") if isinstance(artifacts, Mapping) else None
    if isinstance(canvas, Mapping) and canvas.get("id"):
        return {"id": str(canvas["id"]), "title": str(canvas.get("title") or tool_input.get("title") or "Research canvas")}
    content = str(normalized.get("content") or "")
    return {"id": "", "title": str(tool_input.get("title") or "Research canvas"), "content": content}

