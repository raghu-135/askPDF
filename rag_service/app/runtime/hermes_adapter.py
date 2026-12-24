"""HTTP adapter for the independent Hermes runtime service."""

from __future__ import annotations

import os
import hashlib
import json
from dataclasses import replace
from typing import Any, Mapping

from runtime_protocol.contracts import (
    AgentDefinition,
    AgentRuntimeRequest,
    AgentRuntimeResult,
    RuntimeApprovalResponse,
    RuntimeCapabilities,
    RuntimeCapabilityDisabledReason,
    RuntimeCapabilitySemantics,
    RuntimeFeatureId,
    RuntimeFeatureDescriptor,
    RuntimeOperationId,
    RuntimeSupportLevel,
    RuntimeValidationResult,
)
from runtime_protocol.errors import RuntimeError
from runtime_protocol.protocol import json_payload
from app.runtime.adapter import AgentRuntimeAdapter
from app.runtime.http_transport import RuntimeTransportConnector
from app.runtime.hermes_config import HermesConfigurationError, hermes_runtime_enabled, validate_hermes_model_compatibility
from app.models.llm_server_client import check_model_supports_tools
from app.mcp.execution_context_token import execution_context_ttl_seconds, issue_execution_context_token
from app.tools.context import ToolInvocationContext


class HermesRuntimeAdapter(AgentRuntimeAdapter):
    framework = "hermes"
    builder_id = "hermes_agent"
    visualization_id = "hermes.session"
    implemented_operations = frozenset({
        RuntimeOperationId.RUN_START,
        RuntimeOperationId.RUN_CANCEL,
        RuntimeOperationId.RUN_APPROVAL_RESPOND,
        RuntimeOperationId.RUN_INSPECT_STATE,
    })

    async def prepare_request(
        self,
        request: AgentRuntimeRequest,
        *,
        context: Any,
    ) -> AgentRuntimeRequest:
        task_context = getattr(context, "task_context", None)
        spec = dict(getattr(context, "resolved_spec", {}) or {})
        config = dict(spec.get("config") or {})
        raw_profile = spec.get("managed_profile")
        has_managed_profile = isinstance(raw_profile, Mapping)
        profile = dict(raw_profile) if has_managed_profile else {}
        raw_mcp = profile.get("mcp") if has_managed_profile else config.get("mcp")
        mcp = dict(raw_mcp) if isinstance(raw_mcp, Mapping) else {}
        allowed_tools = list(mcp.get("allowed_tool_ids") or [])
        from app.services.tool_approval import BROWSER_MCP_TOOL_NAMES
        from runtime_protocol.permission_modes import resolve_browser_access_mode

        permissions = dict(task_context.permissions or {}) if task_context is not None else {}
        browser_mode = resolve_browser_access_mode(
            browser_access_mode=permissions.get("browser_access_mode"),
            config=config,
        )
        if browser_mode == "off":
            allowed_tools = [name for name in allowed_tools if name not in BROWSER_MCP_TOOL_NAMES]
        approval_task_id = str(
            (task_context.task_id if task_context is not None else None) or request.task_id or ""
        ) or None
        if not approval_task_id or not allowed_tools:
            return request
        context_data = dict(getattr(task_context, "context_data", {}) or {}) if task_context is not None else {}
        data = {**context_data, **(task_context.to_dict() if task_context is not None else {})}
        limits = dict(getattr(task_context, "limits", {}) or {}) if task_context is not None else {}
        if task_context is not None:
            from app.runtime.budgets import apply_deep_agent_env_overrides

            try:
                limits = apply_deep_agent_env_overrides(limits, "hermes")
            except ValueError:
                pass
        from app.services.tool_approval import invocation_policies
        approval_policy = invocation_policies(
            config,
            permissions=task_context.permissions if task_context is not None else None,
            task_id=approval_task_id,
        )
        raw_model_policy = profile.get("model_policy") if has_managed_profile else config
        model_policy = dict(raw_model_policy) if isinstance(raw_model_policy, Mapping) else {}
        from app.runtime.vision_tools import filter_tools_for_model_capabilities

        model_name = str(
            model_policy.get("model")
            or (None if has_managed_profile else config.get("llm_model"))
            or config.get("model")
            or ""
        )
        allowed_tools = await filter_tools_for_model_capabilities(allowed_tools, model_name=model_name)
        ttl_seconds = execution_context_ttl_seconds(
            limits,
            max_duration_seconds=int(config.get("max_duration_seconds") or 0) or None,
        )
        context_window = int(
            profile.get("context_window")
            or config.get("context_window")
            or data.get("context_window")
            or 65_536
        )
        user_question = str((dict(request.input or {})).get("question") or data.get("question") or "").strip()
        extensions = {
            "task_id": approval_task_id,
            "approval_task_id": approval_task_id,
            "runtime": "hermes",
            "tool_approval_policy": approval_policy,
            "llm_model": model_policy.get("model") or (None if has_managed_profile else config.get("llm_model")),
            "correction_context_sha256": hashlib.sha256(json.dumps(
                data.get("active_corrections") or [], sort_keys=True,
                separators=(",", ":"), ensure_ascii=True,
            ).encode()).hexdigest(),
        }
        if user_question:
            extensions["user_question"] = user_question
        tool_context = ToolInvocationContext(
            thread_id=request.thread_id,
            run_id=request.run_id,
            embedding_model=context.embedding_model,
            context_window=context_window,
            use_web_search=mcp.get("runtime_profile") == "askpdf-deep-external",
            use_browser_access=browser_mode != "off",
            use_reranker=True,
            extensions=extensions,
        )
        token = issue_execution_context_token(
            tool_context,
            task_id=approval_task_id,
            allowed_tools=allowed_tools,
            ttl_seconds=ttl_seconds,
        )
        updated_input = {
            **dict(request.input),
            "task_context": data,
            "mcp_execution_context_token": token,
        }
        question = str(updated_input.get("question") or user_question or "").strip()
        from runtime_protocol.document_visual_inspection import canvas_emit_enabled, format_document_visual_section
        from app.services.document_visual_prefetch import prefetch_document_visual_inspection_for_context

        if canvas_emit_enabled(allowed_tools):
            inspection_outcome = await prefetch_document_visual_inspection_for_context(
                allowed_tool_ids=allowed_tools,
                task_context=data,
                context=tool_context,
            )
            updated_input["document_visual_inspection"] = inspection_outcome
            visual_section = format_document_visual_section(inspection_outcome)
            if visual_section:
                question = f"{question}\n\n{visual_section}".strip() if question else visual_section
                updated_input["question"] = question
        return replace(request, input=updated_input)

    def __init__(self, base_url: str | None = None, **kwargs: Any) -> None:
        configured_base_url = base_url or os.getenv("HERMES_RUNTIME_URL", "").strip()
        if not configured_base_url:
            raise RuntimeError("runtime_configuration_invalid", "HERMES_RUNTIME_URL is required for the Hermes runtime")
        self.transport = RuntimeTransportConnector(
            base_url=configured_base_url,
            framework=self.framework,
            authorization_env="HERMES_RUNTIME_TOKEN",
            visualization_id=self.visualization_id,
            replay_by_event_id=True,
            **kwargs,
        )

    async def aclose(self) -> None:
        await self.transport.aclose()

    def _ensure_enabled(self) -> None:
        if not hermes_runtime_enabled():
            raise RuntimeError("runtime_disabled", "Hermes runtime is disabled")
        try:
            validate_hermes_model_compatibility()
        except HermesConfigurationError as exc:
            raise RuntimeError("runtime_configuration_invalid", str(exc)) from exc

    async def start(self, request: AgentRuntimeRequest, *, context: Any, event_sink: Any = None) -> AgentRuntimeResult:
        self._ensure_enabled()
        resolved_spec = dict(getattr(context, "resolved_spec", None) or {})
        model = str(((resolved_spec.get("managed_profile") or {}).get("model_policy") or {}).get("model") or "").strip()
        if not model or not await check_model_supports_tools(model):
            raise RuntimeError(
                "runtime_model_tool_calling_unsupported",
                "The selected model cannot invoke the tools required by Hermes",
                details={"framework": self.framework, "model": model or None},
            )
        return await self.transport._stream("/v1/runs/start", request, context=context, payload=None, event_sink=event_sink)

    async def capabilities(self, definition: AgentDefinition) -> RuntimeCapabilities:
        capabilities = await self.deployment_capabilities()
        policy = definition.definition_metadata.get("runtime_policy") or definition.definition_metadata.get("hermes_policy")
        if not isinstance(policy, Mapping):
            return capabilities

        def feature(enabled: bool, semantics: RuntimeCapabilitySemantics, details: Mapping[str, Any]) -> RuntimeFeatureDescriptor:
            return RuntimeFeatureDescriptor(
                support=RuntimeSupportLevel.NATIVE if enabled else RuntimeSupportLevel.UNSUPPORTED,
                enabled=enabled,
                disabled_reason=(
                    None
                    if enabled
                    else RuntimeCapabilityDisabledReason.DEFINITION_POLICY
                ),
                semantics=semantics,
                details=dict(details),
            )

        features = dict(capabilities.features)
        allowed_tools = tuple(str(item) for item in policy.get("allowed_tool_ids", ()) if item)
        features.update({
            RuntimeFeatureId.TOOLS: feature(
                bool(allowed_tools),
                RuntimeCapabilitySemantics.DEFINITION_TOOL_POLICY,
                {"allowed_tool_ids": list(allowed_tools)},
            ),
            RuntimeFeatureId.MEMORY: feature(
                bool(policy.get("allow_persistent_memory")),
                RuntimeCapabilitySemantics.DEFINITION_TOOL_POLICY,
                {"persistent": bool(policy.get("allow_persistent_memory"))},
            ),
            RuntimeFeatureId.DELEGATION: feature(
                bool(policy.get("allow_subagents")),
                RuntimeCapabilitySemantics.PRODUCT_MANAGED_SUBAGENTS,
                {"enabled": bool(policy.get("allow_subagents"))},
            ),
            RuntimeFeatureId.SKILLS: feature(
                bool(policy.get("skills")),
                RuntimeCapabilitySemantics.DEFINITION_TOOL_POLICY,
                {"skills": list(policy.get("skills", ()))},
            ),
        })
        operations = dict(capabilities.operations)
        approval = operations.get(RuntimeOperationId.RUN_APPROVAL_RESPOND)
        if approval is not None and not bool(policy.get("approval_enabled", True)):
            operations[RuntimeOperationId.RUN_APPROVAL_RESPOND] = replace(
                approval,
                enabled=False,
                disabled_reason=RuntimeCapabilityDisabledReason.DEFINITION_POLICY,
            )
        return replace(capabilities, operations=operations, features=features)

    async def deployment_capabilities(self) -> RuntimeCapabilities:
        self._ensure_enabled()
        value = await self.transport._json("GET", "/v1/capabilities")
        from runtime_protocol.transport import capabilities_from_dict
        try:
            capabilities = value["capabilities"]
            if not isinstance(capabilities, Mapping):
                raise ValueError("capabilities must be an object")
            return capabilities_from_dict(capabilities)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("runtime_protocol_error", "Agent runtime returned malformed capabilities") from exc

    async def readiness(self) -> Mapping[str, Any]:
        if not hermes_runtime_enabled():
            return {"status": "not_ready", "reason": "runtime_disabled"}
        self._ensure_enabled()
        return await self.transport._readiness()

    async def validate(
        self,
        definition: AgentDefinition,
        spec: Mapping[str, Any],
        *,
        options: Mapping[str, Any] | None = None,
    ) -> RuntimeValidationResult:
        value = await self.transport._json(
            "POST",
            "/v1/validate",
            json=json_payload({
                "definition": definition.to_dict(),
                "spec": dict(spec),
                "options": dict(options or {}),
            }),
        )
        from runtime_protocol.transport import validation_from_dict
        return validation_from_dict(value["validation"])

    async def resume(self, request: AgentRuntimeRequest, *, interrupt: Mapping[str, Any], context: Any, event_sink: Any = None) -> AgentRuntimeResult:
        self._unsupported("run.resume", "Hermes resume is not supported by the pinned runs API")

    async def continue_run(self, request: AgentRuntimeRequest, *, context: Any, event_sink: Any = None) -> AgentRuntimeResult | None:
        self._ensure_enabled()
        if request.continuation is None or not request.continuation.payload.get("upstream_run_id"):
            raise RuntimeError("runtime_binding_missing", "Hermes continuation requires an upstream run binding")
        result = await self.transport._stream(f"/v1/runs/{request.run_id}/continue", request, context=context, payload=None, event_sink=event_sink)
        return None if result.status == "no_continuation" else result

    async def cancel(self, request: AgentRuntimeRequest) -> Mapping[str, Any]:
        self._ensure_enabled()
        if request.continuation is None or not request.continuation.payload.get("upstream_run_id"):
            raise RuntimeError("runtime_binding_missing", "Hermes cancellation requires an upstream run binding")
        value = await self.transport._json(
            "POST",
            f"/v1/runs/{request.run_id}/cancel",
            request=request,
            timeout=self.transport._cancel_request_timeout(),
            json=json_payload({"request": request.to_dict(), "continuation": request.continuation.to_dict()}),
        )
        result = dict(value or {})
        if result.get("status") == "already_terminal":
            status = result.get("upstream_status")
            if status not in {"completed", "failed", "cancelled"}:
                raise RuntimeError("runtime_response_invalid", "Hermes returned an invalid terminal cancellation status")
            result["status"] = status
        return result

    async def respond_to_approval(self, request: AgentRuntimeRequest, response: RuntimeApprovalResponse) -> Mapping[str, Any]:
        self._ensure_enabled()
        if request.continuation is None or not request.continuation.payload.get("upstream_run_id"):
            raise RuntimeError("runtime_binding_missing", "Hermes approval requires an upstream run binding")
        if response.decision not in {"approve", "reject"}:
            raise RuntimeError("invalid_approval_response", "Hermes approvals support approve or reject")
        choice = response.scope if response.decision == "approve" else "deny"
        if choice not in {"once", "session", "always", "deny"}:
            raise RuntimeError("invalid_approval_response", "Hermes approval scope is invalid")
        value = await self.transport._json(
            "POST",
            f"/v1/runs/{request.run_id}/approval",
            request=request,
            json=json_payload({
                "request": request.to_dict(),
                "continuation": request.continuation.to_dict(),
                "response": {"choice": choice, "resolve_all": choice in {"session", "always"}},
            }),
        )
        return dict(value or {})

    async def inspect_state(self, request: AgentRuntimeRequest) -> Mapping[str, Any]:
        self._ensure_enabled()
        if request.continuation is None or not request.continuation.payload.get("upstream_run_id"):
            raise RuntimeError("runtime_binding_missing", "Hermes inspection requires an upstream run binding")
        value = await self.transport._json(
            "POST",
            f"/v1/runs/{request.run_id}/inspect",
            request=request,
            json=json_payload({"request": request.to_dict(), "continuation": request.continuation.to_dict()}),
        )
        return dict(value or {})
