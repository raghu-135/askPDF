"""LangChain tool wrappers backed only by the control-plane MCP HTTP endpoint."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ConfigDict, Field, field_validator
from langgraph.types import interrupt
from langgraph.func import task
from langgraph.config import get_config

from langgraph_runtime.agent.tool_registry import TOOL_FRIENDLY_CONFIG
from langgraph_runtime.canvas_draft_contract import CANVAS_PUBLISH_DRAFT_HINT
from runtime_protocol.tool_approval import stable_invocation_id
from runtime_protocol.mcp_media import extract_mcp_transport_content_blocks
from runtime_protocol.tool_contract import normalize_tool_result

from langgraph_runtime.mcp_media_store import store_mcp_images


class MCPUnavailableError(RuntimeError):
    def __init__(self, tool_name: str, *, cause: BaseException | None = None, retryable: bool = True, category: str = "connection", **_: Any) -> None:
        super().__init__(f"MCP {category} failure for tool {tool_name!r}")
        self.tool_name = tool_name
        self.cause = cause
        self.retryable = retryable
        self.category = category

    def as_dict(self) -> dict[str, Any]:
        """Return the bounded runtime-local error shape consumed by workflows."""

        cause = str(self.cause or "MCP request failed")[:700]
        return {
            "code": "mcp_protocol_error" if self.category == "protocol" else "mcp_unavailable",
            "type": type(self).__name__,
            "message": str(self)[:700],
            "raw_message": cause,
            "retryable": self.retryable,
            "tool_name": self.tool_name,
            "category": self.category,
        }


class MCPProtocolError(MCPUnavailableError):
    """A non-retryable malformed MCP response, distinct from connectivity."""

    def __init__(self, tool_name: str, *, cause: BaseException) -> None:
        super().__init__(tool_name, cause=cause, retryable=False, category="protocol")

    def as_dict(self) -> dict[str, Any]:
        value = super().as_dict()
        value["code"] = "mcp_protocol_error"
        value["category"] = "protocol"
        return value


def _decode_result(name: str, result: Any, text: str) -> dict[str, Any]:
    structured = getattr(result, "structuredContent", None)
    if not isinstance(structured, dict):
        if getattr(result, "isError", False):
            diagnostic = str(text or "MCP tool returned an error")[:700]
            return normalize_tool_result({
                "ok": False,
                "content": "",
                "sources": [],
                "artifacts": {},
                "warnings": ["mcp_protocol_error"],
                "error": {"code": "mcp_protocol_error", "message": diagnostic, "type": "MCPProtocolError", "retryable": False, "evidence_gap": False},
                "metrics": {"elapsed_ms": 0.0, "result_chars": 0, "source_count": 0, "warning_count": 1},
                "trace": {"tool_name": name},
            }, tool_name=name)
        raise ValueError(f"MCP tool {name!r} returned no structuredContent")
    required = {"ok", "content", "sources", "artifacts", "warnings", "error", "metrics", "trace"}
    missing = sorted(required - set(structured))
    if missing:
        raise ValueError(f"MCP tool {name!r} returned malformed structuredContent; missing: {', '.join(missing)}")
    if not isinstance(structured["ok"], bool):
        raise ValueError(f"MCP tool {name!r} returned malformed structuredContent; ok must be boolean")
    is_error = getattr(result, "isError", False)
    if not isinstance(is_error, bool):
        raise ValueError(f"MCP tool {name!r} returned malformed isError")
    if structured["ok"] != (not is_error):
        raise ValueError(f"MCP tool {name!r} returned contradictory success/error envelope")
    if not isinstance(structured["content"], str):
        raise ValueError(f"MCP tool {name!r} returned malformed content")
    if not isinstance(structured["sources"], list) or not all(isinstance(item, dict) for item in structured["sources"]):
        raise ValueError(f"MCP tool {name!r} returned malformed sources or artifacts")
    if not isinstance(structured["artifacts"], dict):
        raise ValueError(f"MCP tool {name!r} returned malformed artifacts")
    if not isinstance(structured["warnings"], list) or not all(isinstance(item, str) for item in structured["warnings"]):
        raise ValueError(f"MCP tool {name!r} returned malformed warnings")
    if not isinstance(structured["metrics"], dict) or not isinstance(structured["trace"], dict):
        raise ValueError(f"MCP tool {name!r} returned malformed warnings, metrics, or trace")
    if not structured["ok"] and not isinstance(structured.get("error"), dict):
        raise ValueError(f"MCP tool {name!r} returned a failure without structured error")
    # Validate the exact shared envelope as the final boundary check.  The
    # human-readable MCP content is deliberately not used as a fallback:
    # structuredContent is the only canonical result representation.
    return normalize_tool_result(structured, tool_name=name)


class _OpenArguments(BaseModel):
    model_config = ConfigDict(extra="allow")


class _QueryArguments(_OpenArguments):
    query: str = Field(min_length=1, max_length=4000)


class _BrowserNavigateArguments(BaseModel):
    model_config = ConfigDict(extra="ignore")

    url: str = Field(min_length=1, max_length=4000)

    @classmethod
    def model_validate(cls, value: Any, **kwargs: Any):
        if isinstance(value, str):
            value = {"url": value}
        elif isinstance(value, Mapping) and "query" in value and "url" not in value:
            value = {**dict(value), "url": value["query"]}
        return super().model_validate(value, **kwargs)


class _SearchArguments(_QueryArguments):
    max_results: int = Field(default=10, ge=1, le=30)


class _SearchKnowledgeArguments(_QueryArguments):
    level: str = "chunk"
    document_id: str | None = None
    section_id: str | None = None
    filters: dict[str, Any] = Field(default_factory=dict)
    max_results: int = Field(default=10, ge=1, le=30)


class _ViewPdfPageArguments(BaseModel):
    document_id: str = Field(min_length=1, max_length=256)
    asset_id: str | None = None
    page: int | None = Field(default=None, ge=1)
    region: str | None = None
    dpi: int | None = Field(default=None, ge=72, le=200)


class _InspectDocumentArguments(BaseModel):
    document_id: str = Field(min_length=1, max_length=256)
    section_id: str | None = None
    cursor: str | None = None
    page_size: int = Field(default=50, ge=1, le=200)

    @field_validator("cursor", mode="before")
    @classmethod
    def _coerce_cursor(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            if stripped.isdigit():
                value = int(stripped)
            else:
                try:
                    decoded = json.loads(base64.urlsafe_b64decode(stripped.encode("ascii")).decode("utf-8"))
                except Exception:
                    return None
                if isinstance(decoded, dict) and decoded.get("kind") == "read_context":
                    return None
                return stripped
        if isinstance(value, int):
            import base64
            payload = json.dumps({"offset": max(0, int(value))}, separators=(",", ":"))
            return base64.urlsafe_b64encode(payload.encode()).decode()
        return value


class _ReadContextArguments(BaseModel):
    source_id: str | None = Field(default=None, max_length=256)
    document_id: str | None = Field(default=None, max_length=256)
    pages: str | int | list[int] | None = None
    expansion: str = "chunk"
    token_budget: int = Field(default=2000, ge=1, le=8000)
    cursor: str | None = None

    @field_validator("expansion", mode="before")
    @classmethod
    def _coerce_expansion(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        key = value.strip().lower()
        aliases = {
            "expand": "section",
            "expanded": "section",
            "full": "section",
            "long": "section",
            "tables": "table",
        }
        return aliases.get(key, value)


class _TimelineArguments(_QueryArguments):
    sources: str = "all"
    order: str = "relevance"
    max_results: int = Field(default=10, ge=1, le=30)


class _ResearchCanvasArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: str = Field(default="create")
    title: str | None = Field(default=None, max_length=160)
    format: str | None = Field(default=None, pattern="^(mdx|tsx)$")
    source: str | None = None
    canvas_id: str | None = None
    old_string: str | None = None
    new_string: str | None = None
    allowed_cite_ids: list[str] = Field(default_factory=list, max_length=200)
    citation_catalog: dict[str, dict[str, Any]] = Field(default_factory=dict)
    supersedes_id: str | None = None
    idempotency_key: str | None = None
    version: int | None = Field(default=None, ge=1)


_ARGUMENT_MODELS: dict[str, type[BaseModel]] = {
    "search_knowledge": _SearchKnowledgeArguments,
    "view_pdf_page": _ViewPdfPageArguments,
    "inspect_document": _InspectDocumentArguments,
    "read_context": _ReadContextArguments,
    "search_thread_conversation_history": _SearchArguments,
    "search_durable_memory": _SearchArguments,
    "search_thread_events": _TimelineArguments,
    "search_web": _QueryArguments,
    "research_canvas": _ResearchCanvasArguments,
    "wikipedia": _QueryArguments,
    "wikidata": _QueryArguments,
    "arxiv": _QueryArguments,
    "pub_med": _QueryArguments,
    "pubmed": _QueryArguments,
    "semanticscholar": _QueryArguments,
    "semantic_scholar": _QueryArguments,
    "stack_exchange": _QueryArguments,
    "yahoo_finance_news": _QueryArguments,
    "browser_navigate": _BrowserNavigateArguments,
}


def _arguments(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        return {"query": value}
    if value is None:
        return {}
    return dict(value)


def coerce_tool_arguments(tool_name: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize MCP tool arguments against the first-party schema."""

    model = _ARGUMENT_MODELS.get(tool_name, _OpenArguments)
    validated = model.model_validate(dict(raw))
    return validated.model_dump(mode="json", exclude_none=True)


async def _call_transport(name: str, arguments: dict[str, Any], config: RunnableConfig | None) -> str:
    url = os.getenv("MCP_LOOPBACK_URL", "").strip()
    if not url:
        raise MCPUnavailableError(name, cause=RuntimeError("MCP_LOOPBACK_URL is required"))
    configurable = dict((config or {}).get("configurable") or {})
    token = str(configurable.get("mcp_execution_context_token") or "")
    if not token:
        raise MCPUnavailableError(name, cause=RuntimeError("MCP execution grant is missing"), retryable=False)
    timeout = float(os.getenv("MCP_REQUEST_TIMEOUT_SECONDS", "120"))
    metadata = {
        "mcp_request_id": str(configurable.get("mcp_request_id") or f"mcp-{uuid4().hex}"),
    }
    try:
        async with httpx.AsyncClient(
            timeout=timeout, headers={"x-askpdf-execution-context": token}
        ) as client:
            async with streamable_http_client(url, http_client=client) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await asyncio.wait_for(session.initialize(), timeout=timeout)
                    listed = await asyncio.wait_for(session.list_tools(), timeout=timeout)
                    if name not in {tool.name for tool in listed.tools}:
                        raise RuntimeError(f"MCP tool {name!r} was not advertised")
                    result = await asyncio.wait_for(
                        session.call_tool(name, arguments, meta=metadata), timeout=timeout
                    )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        category, retryable = classify_mcp_failure(exc)
        raise MCPUnavailableError(name, cause=exc, category=category, retryable=retryable) from exc
    text, images = extract_mcp_transport_content_blocks(result.content)
    if not text:
        text = "".join(getattr(item, "text", "") for item in result.content or [] if getattr(item, "type", None) == "text")
    try:
        payload = _decode_result(name, result, text)
        configurable = dict((config or {}).get("configurable") or {})
        artifacts = payload.get("artifacts") if isinstance(payload.get("artifacts"), dict) else {}
        descriptors = artifacts.get("mcp_media") if isinstance(artifacts.get("mcp_media"), list) else []
        descriptor = descriptors[0] if descriptors and isinstance(descriptors[0], dict) else {}
        render_meta = artifacts.get("render") if isinstance(artifacts.get("render"), dict) else {}
        meta = {**descriptor, **render_meta}
        enriched_images = [
            {**image, "meta": {**meta, **(image.get("meta") if isinstance(image.get("meta"), dict) else {})}}
            for image in images
        ]
        store_mcp_images(
            run_id=str(configurable.get("agent_run_id") or configurable.get("run_id") or ""),
            tool_call_id=str(configurable.get("tool_call_id") or payload.get("trace", {}).get("tool_call_id") or ""),
            images=enriched_images,
        )
    except ValueError as exc:
        raise MCPProtocolError(name, cause=exc) from exc
    return json.dumps(payload, ensure_ascii=False)


async def _call(name: str, arguments: dict[str, Any], config: RunnableConfig | None) -> str:
    """Pause outside MCP's task groups, then retry the exact authorized call."""
    configurable = dict((config or {}).get("configurable") or {})
    metadata = dict((config or {}).get("metadata") or {})
    identity = {
        "run": configurable.get("agent_run_id"),
        "checkpoint": configurable.get("checkpoint_ns") or metadata.get("langgraph_checkpoint_ns"),
        "node": configurable.get("caller_node") or metadata.get("langgraph_node"),
        # Checkpoint replay may advance langgraph_step; omit it so approve-once
        # decisions still match the pending invocation after resume.
        "ordinal": configurable.get("tool_invocation_index", 0),
        "tool": name,
        "arguments": arguments,
    }
    invocation_id = stable_invocation_id(identity)
    gated_arguments = {**arguments, "_askpdf_invocation_id": invocation_id}
    raw = await _call_transport(name, gated_arguments, config)
    payload = json.loads(raw)
    approval_request = (payload.get("artifacts") or {}).get("approval_request")
    if not isinstance(approval_request, dict):
        return raw
    approval_request["node_id"] = str(configurable.get("caller_node") or metadata.get("langgraph_node") or "agent")
    approval_request["proposed_tool"]["caller_node"] = approval_request["node_id"]
    # Product decision persistence is authoritative; the resume value alone
    # cannot grant permission. MCP rechecks the durable decision below.
    interrupt(approval_request)
    raw = await _call_transport(name, gated_arguments, config)
    if (json.loads(raw).get("artifacts") or {}).get("approval_request"):
        raise MCPProtocolError(name, cause=ValueError("The resumed tool invocation has no durable human decision"))
    return raw


@task
async def _checkpointed_call(name: str, arguments: dict[str, Any], parent_config: RunnableConfig | None) -> str:
    native = get_config()
    return await _call(name, arguments, {
        **dict(parent_config or {}),
        "configurable": {**dict((parent_config or {}).get("configurable") or {}), **dict(native.get("configurable") or {})},
        "metadata": {**dict((parent_config or {}).get("metadata") or {}), **dict(native.get("metadata") or {})},
    })


def create_mcp_langchain_tool(tool_name: str, request_model: type[Any] | None = None, *, checkpointed: bool = False) -> BaseTool:
    request_model = request_model or _ARGUMENT_MODELS.get(tool_name, _OpenArguments)

    async def invoke(*args: Any, config: RunnableConfig = None, **kwargs: Any) -> str:
        arguments = dict(kwargs)
        if args:
            arguments.update(_arguments(args[0]))
        arguments = coerce_tool_arguments(tool_name, arguments)
        if checkpointed:
            return await _checkpointed_call(tool_name, arguments, config)
        return await _call(tool_name, arguments, config)

    metadata = TOOL_FRIENDLY_CONFIG.get(tool_name) or {}
    return StructuredTool.from_function(
        coroutine=invoke,
        name=tool_name,
        description=str(metadata.get("description") or tool_name),
        args_schema=request_model,
    )


def classify_mcp_failure(exc: BaseException) -> tuple[str, bool]:
    """Classify failures without confusing transport faults with bad payloads.

    Exception groups are unwrapped because any transport member means the
    request may be retried.  Response decoding and schema errors are raised by
    ``_decode_result`` and remain protocol failures.
    """
    if isinstance(exc, (ExceptionGroup, BaseExceptionGroup)):
        children = getattr(exc, "exceptions", ())
        classifications = [classify_mcp_failure(child) for child in children]
        for category, retryable in classifications:
            if retryable and category in {"timeout", "connection"}:
                return category, True
        return "protocol", False
    if isinstance(exc, httpx.TimeoutException) or isinstance(exc, TimeoutError):
        return "timeout", True
    if isinstance(exc, httpx.TransportError) or isinstance(exc, (OSError, ConnectionError)):
        return "connection", True
    return "protocol", False
