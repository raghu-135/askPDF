"""Framework-specific builder provider for versioned Hermes definitions."""

from __future__ import annotations

from typing import Any, Mapping

from app.runtime.builder import (
    BuilderCapabilities,
    BuilderCatalog,
    UnsupportedRequestOverrideError,
)
from runtime_protocol.contracts import (
    AgentDefinition,
    AgentRuntimeRequest,
    AgentRuntimeResult,
    RuntimeValidationIssue,
    RuntimeValidationResult,
    validated_disabled_operation_ids,
)
from runtime_protocol.errors import RuntimeError
from runtime_protocol.hermes_contract import HERMES_CHAT_PROVIDER, HERMES_MIN_CONTEXT_LENGTH
from app.runtime.hermes_config import hermes_model_context_length
from app.runtime.hermes_profile import resolve_hermes_profile
from app.agent.canvas_v2_authoring import apply_canvas_v2_authoring
from app.agent.prompting import build_tool_registry_and_playbook_sections
from app.agent.tool_registry import get_workflow_prompt_tool_names
from app.prompts.loaders import DEEP_RESEARCH_POLICY_ID, get_deep_research_policy


class HermesBuilderProvider:
    framework = "hermes"
    builder_id = "hermes_agent"
    _task_web_tool_ids = frozenset({"search_web"})
    _task_browser_tool_ids = frozenset({"browser_navigate"})

    def supports_task_web_search(self, definition: AgentDefinition) -> bool:
        allowed_tools = {
            str(value)
            for value in definition.definition_metadata.get("allowed_tool_ids", ())
            if value
        }
        return bool(allowed_tools & self._task_web_tool_ids)

    def supports_task_browser(self, definition: AgentDefinition) -> bool:
        allowed_tools = {
            str(value)
            for value in definition.definition_metadata.get("allowed_tool_ids", ())
            if value
        }
        return bool(allowed_tools & self._task_browser_tool_ids)

    def task_configuration_fields(
        self,
        definition: AgentDefinition,
        spec: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], ...]:
        context_window = hermes_model_context_length(required=False)
        return (
            {"id": "llm_model", "label": "Model", "type": "model", "required": True},
            {"id": "context_window", "label": "Context window", "type": "integer", "required": True, "default": context_window, "minimum": HERMES_MIN_CONTEXT_LENGTH, "read_only": True},
            {"id": "web_search_mode", "label": "Web search", "type": "enum", "required": True, "default": "off", "options": ["off", "ask", "on"], "enabled": self.supports_task_web_search(definition)},
            {"id": "browser_access_mode", "label": "Browser agent", "type": "enum", "required": True, "default": "off", "options": ["off", "ask", "on"], "enabled": self.supports_task_browser(definition)},
        )

    def normalize_task_limits(self, limits: Mapping[str, Any]) -> Mapping[str, Any]:
        # Hermes execution safety limits are owned by hermes-runtime. The
        # control plane forwards only the neutral product limits in the task.
        return dict(limits)
    _allowed_config_keys = {
        "research_policy_id", "system_prompt", "model", "provider", "mcp_server", "allowed_tool_ids",
        "max_output_chars", "max_duration_seconds", "max_event_count",
        "allow_subagents", "allow_persistent_memory", "cancellation_mode",
        "skills", "task_policy", "use_web_search", "use_browser_access", "browser_access_mode",
        "hitl_browser_approval", "context_window",
    }
    _supported_request_override_keys: frozenset[str] = frozenset({
        "llm_model", "context_window", "use_web_search", "browser_access_mode", "use_browser_access",
    })

    def _issues(self, spec: Mapping[str, Any]) -> list[RuntimeValidationIssue]:
        issues: list[RuntimeValidationIssue] = []
        runtime = spec.get("runtime")
        features = runtime.get("features") if isinstance(runtime, Mapping) and isinstance(runtime.get("features"), Mapping) else {}
        try:
            validated_disabled_operation_ids(features.get("disabled_operations"))
        except ValueError as exc:
            issues.append(RuntimeValidationIssue(
                "invalid_disabled_operation",
                str(exc),
                "runtime.features.disabled_operations",
            ))
        if spec.get("schema_version") != 1:
            issues.append(RuntimeValidationIssue("unsupported_schema_version", "Hermes definitions must use schema_version 1", "schema_version"))
        runtime = spec.get("runtime")
        if not isinstance(runtime, Mapping) or runtime.get("kind") != "hermes_agent":
            issues.append(RuntimeValidationIssue("invalid_runtime_kind", "Hermes definitions must use runtime.kind=hermes_agent", "runtime.kind"))
        config = spec.get("config")
        if not isinstance(config, Mapping):
            issues.append(RuntimeValidationIssue("missing_config", "Hermes definitions require a config object", "config"))
        else:
            for key in ("research_policy_id", "system_prompt", "mcp_server", "allowed_tool_ids"):
                if not config.get(key):
                    issues.append(RuntimeValidationIssue("missing_config_field", f"Hermes config requires {key}", f"config.{key}"))
            if config.get("research_policy_id") not in (None, DEEP_RESEARCH_POLICY_ID):
                issues.append(RuntimeValidationIssue("unsupported_research_policy", "Hermes requires the current shared Deep Research policy", "config.research_policy_id"))
            if not isinstance(config.get("allowed_tool_ids"), list) or not all(isinstance(item, str) and item for item in config.get("allowed_tool_ids") or []):
                issues.append(RuntimeValidationIssue("invalid_tool_allowlist", "Hermes allowed_tool_ids must be a non-empty string list", "config.allowed_tool_ids"))
            unknown = sorted(set(config) - self._allowed_config_keys)
            if unknown:
                issues.append(RuntimeValidationIssue("unsupported_config_field", f"Hermes config does not support: {', '.join(unknown)}", "config"))
            for key, minimum in (("max_output_chars", 1), ("max_duration_seconds", 1), ("max_event_count", 1)):
                if key in config and (not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < minimum):
                    issues.append(RuntimeValidationIssue("invalid_limit", f"{key} must be a positive integer", f"config.{key}"))
            if any(key in config for key in ("graph", "nodes", "edges", "route_fn")) or any(key in spec for key in ("graph", "nodes", "edges", "route_fn")):
                issues.append(RuntimeValidationIssue("graph_fields_not_supported", "Hermes definitions cannot contain graph fields", "config"))
            profile_spec = dict(spec)
            profile_config = dict(config)
            raw_browser_mode = profile_config.get("browser_access_mode")
            if raw_browser_mode in (None, ""):
                issues.append(
                    RuntimeValidationIssue(
                        "invalid_hermes_profile",
                        "task_configuration_invalid",
                        "config.browser_access_mode",
                    )
                )
                catalog_browser_mode = ""
            else:
                catalog_browser_mode = str(raw_browser_mode).strip()
            if catalog_browser_mode not in {"", "off", "ask", "on"}:
                issues.append(
                    RuntimeValidationIssue(
                        "invalid_hermes_profile",
                        "task_configuration_invalid",
                        "config.browser_access_mode",
                    )
                )
            elif catalog_browser_mode in {"off", "ask", "on"}:
                profile_config["browser_access_mode"] = catalog_browser_mode
                profile_spec["config"] = profile_config
                try:
                    resolve_hermes_profile(profile_spec)
                except ValueError as exc:
                    issues.append(RuntimeValidationIssue("invalid_hermes_profile", str(exc), "config"))
        return issues

    async def capabilities(self, definition: AgentDefinition) -> BuilderCapabilities:
        return BuilderCapabilities(
            framework=self.framework,
            builder_id=self.builder_id,
            authoring=False,
            transient_tests=False,
            runtime_capabilities=dict(definition.capabilities or {}),
        )

    async def validate(
        self,
        definition: AgentDefinition,
        spec: Mapping[str, Any],
        *,
        options: Mapping[str, Any] | None = None,
    ) -> RuntimeValidationResult:
        issues = self._issues(spec)
        return RuntimeValidationResult(
            valid=not issues,
            issues=tuple(issues),
            normalized_spec=dict(spec) if not issues else None,
            runtime_metadata={"framework": self.framework, "builder_id": self.builder_id, "definition_id": definition.definition_id},
        )

    async def normalize(self, definition: AgentDefinition, spec: Mapping[str, Any], *, options: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        validation = await self.validate(definition, spec, options=options)
        if not validation.valid:
            raise ValueError("; ".join(issue.message for issue in validation.issues))
        return dict(spec)

    def filter_request_overrides(
        self,
        definition: AgentDefinition,
        overrides: Mapping[str, Any] | None,
        *,
        reject_unsupported: bool,
    ) -> Mapping[str, Any]:
        supplied = {
            str(key): value
            for key, value in dict(overrides or {}).items()
            if value is not None
        }
        unsupported = set(supplied) - self._supported_request_override_keys
        if unsupported and reject_unsupported:
            raise UnsupportedRequestOverrideError(unsupported)
        return {
            key: value
            for key, value in supplied.items()
            if key in self._supported_request_override_keys
        }

    async def resolve(self, definition: AgentDefinition, spec: Mapping[str, Any], *, thread_settings: Mapping[str, Any] | None = None, request_overrides: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        resolved = dict(await self.normalize(definition, spec))
        config = dict(resolved.get("config") or {})
        filtered_overrides = dict(self.filter_request_overrides(
            definition,
            request_overrides,
            reject_unsupported=True,
        ))
        selected_model = str(
            filtered_overrides.pop("llm_model", None)
            or (thread_settings or {}).get("llm_model")
            or ""
        ).strip()
        if selected_model:
            config["model"] = selected_model
            config["provider"] = HERMES_CHAT_PROVIDER
        config.update(filtered_overrides)
        # Hermes owns its context window at deployment scope. A generic task
        # request may carry a UI default, but it must not become the MCP
        # execution context for this runtime.
        config["context_window"] = hermes_model_context_length(required=True)
        policy_id = str(config.get("research_policy_id") or "")
        runtime_instructions = str(config.get("system_prompt") or "").strip()
        use_web_search = bool(
            config.get("use_web_search", False)
            or (thread_settings or {}).get("use_web_search", False)
        )
        if "browser_access_mode" not in config:
            raise ValueError("task_configuration_invalid")
        browser_mode = str(config.get("browser_access_mode") or "").strip()
        if browser_mode not in {"off", "ask", "on"}:
            raise ValueError("task_configuration_invalid")
        config["browser_access_mode"] = browser_mode
        use_browser_access = browser_mode != "off"
        merged_tool_instructions: dict[str, str] = {}
        if isinstance(thread_settings, Mapping):
            raw_thread = thread_settings.get("tool_instructions")
            if isinstance(raw_thread, dict):
                merged_tool_instructions.update({str(k): str(v) for k, v in raw_thread.items()})
        raw_config = config.get("tool_instructions")
        if isinstance(raw_config, dict):
            merged_tool_instructions.update({str(k): str(v) for k, v in raw_config.items()})
        tool_sections = build_tool_registry_and_playbook_sections(
            get_workflow_prompt_tool_names(
                use_web_search=use_web_search,
                use_browser_access=use_browser_access,
            ),
            merged_tool_instructions,
            use_web_search=use_web_search,
            use_browser_access=use_browser_access,
        )
        inventory_block = "\n\n".join(
            section
            for section in (
                tool_sections["TOOL_REGISTRY_SECTION"],
                tool_sections["TOOL_PLAYBOOK_SECTION"],
            )
            if section
        )
        config["system_prompt"] = "\n\n".join(
            block
            for block in (
                get_deep_research_policy(policy_id),
                runtime_instructions,
                inventory_block,
            )
            if block
        )
        config = apply_canvas_v2_authoring(config)
        resolved["config"] = config
        resolved["managed_profile"] = resolve_hermes_profile(resolved)
        managed = dict(resolved.get("managed_profile") or {})
        if isinstance(managed, dict):
            managed["instructions"] = config["system_prompt"]
            resolved["managed_profile"] = managed
        return await self.normalize(definition, resolved)

    async def catalog(self, definition: AgentDefinition | None = None) -> BuilderCatalog:
        capabilities = await self.capabilities(definition or AgentDefinition("catalog", self.framework, self.builder_id))
        return BuilderCatalog(
            framework=self.framework,
            builder_id=self.builder_id,
            capabilities=capabilities,
            payload={"schema_version": 1, "definition_ids": ["hermes_rag_agent"], "graph": {"supported": False}},
        )

    async def source(self, definition_id: str) -> Mapping[str, Any]:
        if definition_id != "hermes_rag_agent":
            raise KeyError(definition_id)
        from app.product_orchestration.builtin_workflows import load_builtin_workflows
        return next(item for item in load_builtin_workflows() if item["builtin_key"] == definition_id)

    async def transient_test(self, request: AgentRuntimeRequest, *, context: Any = None, event_sink: Any = None) -> AgentRuntimeResult:
        raise RuntimeError("runtime_capability_unsupported", "Hermes builder tests are not enabled")

    async def resume_transient_test(self, request: AgentRuntimeRequest, *, context: Any = None, event_sink: Any = None) -> AgentRuntimeResult:
        raise RuntimeError("runtime_capability_unsupported", "Hermes resume is not enabled")

    async def cleanup_transient_test(self, request: AgentRuntimeRequest) -> Any:
        return {"status": "unsupported"}
