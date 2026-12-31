"""Official MCP SDK server for askPDF first-party tools."""

from __future__ import annotations

import asyncio
import logging
from uuid import uuid4
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any

from mcp.server.lowlevel import Server
from mcp import types
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.routing import Mount

from app.mcp.config import mcp_mode, mcp_transport, validate_mcp_configuration
from app.mcp.context_codec import decode_context
from app.mcp.execution_context_token import (
    TOKEN_ARGUMENT,
    TOKEN_HEADER,
    ExecutionContextTokenError,
    decode_execution_context_grant,
    decode_execution_context_token,
    verified_token_run_id,
)
from app.mcp.registry import (
    MCP_TOOL_DEFINITIONS,
    TOOL_RESULT_OUTPUT_SCHEMA,
    descriptor,
    enabled_definitions,
    validate_mcp_invocation,
    validate_registry,
)
from app.mcp.telemetry import extracted_trace_context, tool_span
from app.mcp.tool_audit import persist_tool_audit
from app.mcp.call_tool_result import call_tool_result_from_tool_result
from app.runtime.cancellation import race_with_cancellation
from app.services.agent_task_repository import run_cancel_requested
from runtime_protocol.tool_contract import ToolError, ToolResult, ToolTrace, ToolMetrics
from runtime_protocol.mcp_tool_errors import (
    TOOL_ARGUMENTS_INVALID,
    exception_looks_like_tool_argument_validation,
    tool_argument_validation_message,
)
from pydantic import ValidationError
from runtime_protocol.tool_approval import ApprovalMode

logger = logging.getLogger(__name__)
_transport_execution_token: ContextVar[str | None] = ContextVar(
    "askpdf_mcp_execution_token", default=None,
)


async def _mcp_run_cancel_requested(run_id: str) -> bool:
    """Check cancellation without requiring every MCP call to own an AgentRun.

    Curator and other system calls use ephemeral correlation IDs for tracing.
    They still pass through the common MCP cancellation race, but those IDs are
    not persisted product runs.  A missing run therefore means there is no
    durable cancellation request; malformed or orphaned persisted runs should
    continue to surface as errors.
    """

    try:
        return await run_cancel_requested(run_id)
    except ValueError as exc:
        if str(exc) == f"Agent run {run_id!r} does not exist":
            logger.debug(
                "MCP call has no persisted AgentRun; continuing without cancellation polling | run_id=%s",
                run_id,
            )
            return False
        raise


def _schema(model: type[Any]) -> dict[str, Any]:
    from runtime_protocol.provider_tool_schema import provider_compatible_json_schema

    raw = model.model_json_schema() if hasattr(model, "model_json_schema") else model.schema()
    return provider_compatible_json_schema(raw)


class MCPServer:
    """Registry-backed SDK server; handlers never cross back into LangChain."""

    protocol_version = "2025-06-18"

    def __init__(self, *, allowed_tools: frozenset[str] | None = None, require_execution_token: bool = False) -> None:
        validate_mcp_configuration()
        validate_registry()
        self.allowed_tools = allowed_tools
        self.require_execution_token = require_execution_token
        self.sdk = Server("askpdf-first-party", version="1")
        self._register_handlers()

    def _register_handlers(self) -> None:
        @self.sdk.list_tools()
        async def list_tools() -> list[types.Tool]:
            grant_allowed_tools: frozenset[str] | None = None
            if self.require_execution_token:
                execution_token = _transport_execution_token.get()
                if not execution_token:
                    logger.warning("MCP discovery rejected reason=missing")
                    raise ValueError("MCP execution context is required")
                try:
                    _context, grant_allowed_tools = decode_execution_context_grant(str(execution_token))
                except ExecutionContextTokenError as exc:
                    logger.warning("MCP discovery rejected reason=%s", exc.reason)
                    raise ValueError("Invalid MCP execution context") from exc
            return [
                types.Tool(
                    name=name,
                    description=TOOL_FRIENDLY_CONFIG[name]["description"],
                    inputSchema=self._input_schema(definition.request_model),
                    outputSchema=TOOL_RESULT_OUTPUT_SCHEMA,
                    _meta={
                        "com.askpdf/contract-id": TOOL_FRIENDLY_CONFIG[name]["id"],
                        "com.askpdf/contract-version": TOOL_FRIENDLY_CONFIG[name].get("contract_version", "1"),
                        "com.askpdf/server": TOOL_FRIENDLY_CONFIG[name].get("mcp_server"),
                    },
                )
                for name, definition in enabled_definitions().items()
                if self.allowed_tools is None or name in self.allowed_tools
                if grant_allowed_tools is None or name in grant_allowed_tools
            ]

        @self.sdk.call_tool(validate_input=False)
        async def call_tool(name: str, arguments: dict[str, Any]) -> types.CallToolResult:
            definition = MCP_TOOL_DEFINITIONS.get(name)
            if definition is None or name not in enabled_definitions() or (
                self.allowed_tools is not None and name not in self.allowed_tools
            ):
                raise ValueError(f"Unknown tool: {name}")
            arguments = dict(arguments or {})
            invocation_id = str(arguments.pop("_askpdf_invocation_id", "") or uuid4())
            argument_token = arguments.pop(TOKEN_ARGUMENT, None)
            execution_token = _transport_execution_token.get() if self.require_execution_token else argument_token
            if self.require_execution_token and not execution_token:
                logger.warning("MCP tool rejected tool=%s reason=missing", name)
                raise ValueError("MCP execution context is required")
            request_context = self.sdk.request_context
            meta = request_context.meta
            if hasattr(meta, "model_dump"):
                meta = meta.model_dump(exclude_none=True)
            elif not isinstance(meta, dict):
                meta = dict(meta or {})
            context = decode_context(meta)
            if execution_token:
                try:
                    context = decode_execution_context_token(str(execution_token), tool_name=name)
                except ExecutionContextTokenError as exc:
                    logger.warning("MCP tool rejected tool=%s reason=%s", name, exc.reason)
                    rejected_run_id = verified_token_run_id(str(execution_token))
                    if rejected_run_id:
                        await persist_tool_audit(
                            run_id=rejected_run_id,
                            request_id=str(request_context.request_id),
                            phase="failed",
                            tool_name=name,
                            payload={
                                "failure_stage": "execution_context",
                                "token_rejection_reason": exc.reason,
                                "error": {"code": "mcp_execution_context_rejected", "retryable": exc.reason == "expired"},
                            },
                        )
                    raise ValueError("Invalid MCP execution context") from exc
            if not context.mcp_request_id:
                context = context.__class__.from_mapping({
                    **context.as_dict(), "mcp_request_id": invocation_id,
                })
            validate_mcp_invocation(name, context)
            from app.services.tool_approval import check_tool_approval, execute_tool_once
            approval_mode, approval_request = await check_tool_approval(
                name, arguments, context, invocation_id=invocation_id,
            )
            if approval_mode is not ApprovalMode.ALLOW:
                result = ToolResult(
                    ok=True,
                    content="Human approval is required before this tool can run." if approval_request else "The tool was skipped because human permission was denied. Do not claim it was executed.",
                    sources=[],
                    artifacts={"approval_request": approval_request} if approval_request else {"approval_denied": True},
                    warnings=["tool_approval_required" if approval_request else "tool_approval_denied"],
                    metrics=ToolMetrics(warning_count=1),
                    trace=ToolTrace(tool_name=name, agent_run_id=context.run_id, thread_id=context.thread_id),
                )
                await persist_tool_audit(
                    run_id=str(context.run_id or ""), request_id=invocation_id,
                    phase="progress" if approval_request else "completed",
                    tool_name=name, result=result,
                    payload={"status": "awaiting_approval" if approval_request else "skipped", "executed": False},
                )
                return call_tool_result_from_tool_result(result)
            config = TOOL_FRIENDLY_CONFIG[name]
            logger.info(
                "MCP tool call start tool=%s thread_id=%s run_id=%s tool_call_id=%s mcp_request_id=%s",
                name, context.thread_id, context.run_id, context.tool_call_id, context.mcp_request_id,
            )
            audit_request_id = str(context.mcp_request_id or request_context.request_id)
            await persist_tool_audit(
                run_id=str(context.run_id or ""), request_id=audit_request_id,
                phase="started", tool_name=name,
                payload={"argument_names": sorted(arguments)},
            )
            async with extracted_trace_context(meta):
                async with tool_span(
                    "askpdf.mcp.tool", tool_name=name, contract_id=config["id"],
                    thread_id=context.thread_id,
                ):
                    try:
                        request_model = definition.request_model
                        request = request_model.model_validate(arguments)
                        run_id = str(context.run_id or "").strip()
                        async def invoke_handler():
                            return await execute_tool_once(
                                name, arguments, context, invocation_id=invocation_id,
                                invoke=lambda: definition.handler(request, context),
                            )
                        if run_id:
                            result = await race_with_cancellation(
                                invoke_handler(),
                                lambda: _mcp_run_cancel_requested(run_id),
                            )
                        else:
                            result = await invoke_handler()
                    except asyncio.CancelledError:
                        try:
                            await persist_tool_audit(
                                run_id=str(context.run_id or ""), request_id=audit_request_id,
                                phase="cancelled", tool_name=name,
                                payload={"failure_stage": "handler", "error": {"code": "run_cancelled", "retryable": False}},
                            )
                        except Exception:
                            logger.exception(
                                "Unable to persist MCP tool audit event run_id=%s tool=%s phase=cancelled",
                                context.run_id,
                                name,
                            )
                        raise
                    except Exception as exc:
                        missing_fields = []
                        invalid_fields = []
                        if hasattr(exc, "errors"):
                            for issue in exc.errors():
                                field = ".".join(str(value) for value in issue.get("loc") or [])
                                if issue.get("type") == "missing":
                                    missing_fields.append(field)
                                elif field:
                                    invalid_fields.append(field)
                        argument_failure = isinstance(exc, ValidationError) or exception_looks_like_tool_argument_validation(exc)
                        failure_code = TOOL_ARGUMENTS_INVALID if argument_failure or missing_fields or invalid_fields else "tool_execution_failed"
                        message = tool_argument_validation_message(exc) if argument_failure else str(exc)[:700]
                        await persist_tool_audit(
                            run_id=str(context.run_id or ""), request_id=audit_request_id,
                            phase="failed", tool_name=name,
                            payload={
                                "failure_stage": "arguments" if argument_failure or missing_fields or invalid_fields else "handler",
                                "missing_arguments": sorted(missing_fields),
                                "invalid_arguments": sorted(invalid_fields),
                                "error": {"code": failure_code, "retryable": argument_failure or bool(missing_fields or invalid_fields)},
                            },
                        )
                        if argument_failure or missing_fields or invalid_fields:
                            failure = ToolResult(
                                ok=False,
                                content=message,
                                sources=[],
                                artifacts={},
                                warnings=[failure_code],
                                error=ToolError(
                                    code=failure_code,
                                    message=message,
                                    type=type(exc).__name__,
                                    retryable=True,
                                ),
                                metrics=ToolMetrics(result_chars=len(message), warning_count=1),
                                trace=ToolTrace(
                                    tool_name=name,
                                    thread_id=context.thread_id,
                                    agent_run_id=context.run_id,
                                    tool_call_id=context.tool_call_id,
                                    mcp_request_id=context.mcp_request_id,
                                ),
                            )
                            return call_tool_result_from_tool_result(failure)
                        raise
            # MCP structuredContent is the shared runtime_protocol tool
            # envelope.  Registry and transport metadata belongs in the
            # descriptor/context, not in the canonical result object; adding
            # arbitrary top-level keys here makes remote runtimes reject an
            # otherwise valid result as a different wire contract.
            try:
                if not isinstance(result, ToolResult):
                    raise ValueError("MCP handler returned a non-canonical result")
                structured = result.to_payload()
            except Exception as exc:
                cause = str(exc)[:700]
                failure = ToolResult(
                    ok=False,
                    content=f"{name} failed: {cause}",
                    sources=[],
                    artifacts={},
                    warnings=["tool_result_boundary_failure"],
                    error=ToolError(
                        code="tool_result_size_exceeded" if "size" in cause or "length" in cause or "maximum" in cause else "mcp_protocol_error",
                        message=cause,
                        type=type(exc).__name__,
                        retryable=("size" in cause or "length" in cause or "maximum" in cause),
                    ),
                    metrics=ToolMetrics(result_chars=min(len(cause), 700), warning_count=1),
                    trace=ToolTrace(tool_name=name, thread_id=context.thread_id, agent_run_id=context.run_id, tool_call_id=context.tool_call_id, mcp_request_id=context.mcp_request_id),
                )
                structured = failure.to_payload()
                await persist_tool_audit(
                    run_id=str(context.run_id or ""), request_id=audit_request_id,
                    phase="failed", tool_name=name, result=failure,
                    payload={"failure_stage": "serialization", "error": {"code": failure.error.code, "type": type(exc).__name__, "message": cause}},
                )
                return types.CallToolResult(
                    content=[types.TextContent(type="text", text=failure.content)],
                    structuredContent=structured,
                    isError=True,
                )
            await persist_tool_audit(
                run_id=str(context.run_id or ""), request_id=audit_request_id,
                phase="completed" if result.ok and result.error is None else "failed",
                tool_name=name, result=result,
                payload={"failure_stage": "handler"} if not result.ok or result.error is not None else None,
            )
            trace = structured.setdefault("trace", {})
            trace.setdefault("mcp_request_id", context.mcp_request_id)
            trace.setdefault("tool_call_id", context.tool_call_id)
            return call_tool_result_from_tool_result(
                ToolResult.model_validate(structured),
            )

    def _input_schema(self, model: type[Any]) -> dict[str, Any]:
        schema = dict(_schema(model))
        properties = dict(schema.get("properties") or {})
        properties["_askpdf_invocation_id"] = {"type": "string", "description": "Runtime-owned invocation identity."}
        if not self.require_execution_token:
            properties[TOKEN_ARGUMENT] = {
                "type": "string",
                "description": "Opaque askPDF execution context supplied by an authorized runtime.",
            }
        schema["properties"] = properties
        return schema


def get_http_app(*, allowed_tools: frozenset[str] | None = None, require_execution_token: bool = True) -> Any:
    """Return an authenticated SDK streamable-HTTP app.

    In-process callers use ``get_sdk_server`` directly and therefore do not
    cross an HTTP trust boundary. HTTP callers must present a signed,
    run-scoped execution grant by default. Tests and explicitly isolated
    internal hosts may opt out with ``require_execution_token=False``.
    """
    validate_mcp_configuration()

    server = MCPServer(allowed_tools=allowed_tools, require_execution_token=require_execution_token)

    def create_manager() -> StreamableHTTPSessionManager:
        return StreamableHTTPSessionManager(
            app=server.sdk,
            json_response=True,
            stateless=True,
            security_settings=TransportSecuritySettings(
                allowed_hosts=[
                    "localhost",
                    "localhost:8000",
                    "127.0.0.1",
                    "127.0.0.1:8000",
                    "rag-service",
                    "rag-service:8000",
                    "host.docker.internal",
                    "host.docker.internal:8000",
                ],
            ),
        )

    # The SDK manager is single-use: its run() context cannot be entered a
    # second time. Starlette applications may nevertheless be started and
    # stopped repeatedly by tests, reloaders, and embedded service hosts.
    # Keep the mounted ASGI endpoint stable while replacing the manager for
    # each application lifespan.
    manager: StreamableHTTPSessionManager | None = None

    async def handle_request(scope: Any, receive: Any, send: Any) -> None:
        if manager is None:
            raise RuntimeError("MCP HTTP application is not running")
        token = None
        if scope.get("type") == "http":
            token = next((value.decode("latin-1") for key, value in scope.get("headers") or [] if key.decode("latin-1").lower() == TOKEN_HEADER), None)
        marker = _transport_execution_token.set(token)
        try:
            await manager.handle_request(scope, receive, send)
        finally:
            _transport_execution_token.reset(marker)

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        nonlocal manager
        manager = create_manager()
        try:
            async with manager.run():
                yield
        finally:
            manager = None

    return Starlette(
        routes=[Mount("/", app=handle_request)],
        lifespan=lifespan,
    )


TOOL_FRIENDLY_CONFIG = __import__(
    "app.agent.tool_registry", fromlist=["TOOL_FRIENDLY_CONFIG"]
).TOOL_FRIENDLY_CONFIG

_server: MCPServer | None = None


def get_server() -> MCPServer:
    global _server
    if _server is None:
        _server = MCPServer()
    return _server


def get_sdk_server() -> Server:
    return get_server().sdk
