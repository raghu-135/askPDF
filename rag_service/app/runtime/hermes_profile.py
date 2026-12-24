"""Deterministic askPDF Hermes definition to managed-profile resolution."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping
from runtime_protocol.hermes_contract import (
    HERMES_EXTERNAL_PROFILE, HERMES_OFFLINE_PROFILE,
)
from app.runtime.budgets import configured_budget_value
HERMES_BASE_TOOL_IDS = (
    "get_thread_shape",
    "search_knowledge",
    "inspect_document",
    "view_pdf_page",
    "read_context",
    "search_durable_memory",
    "search_thread_conversation_history",
    "search_thread_events",
    "research_canvas",
)
HERMES_BROWSER_TOOL_IDS = (
    "browser_navigate",
    "browser_snapshot",
    "browser_act",
    "browser_read",
    "browser_save_to_thread",
)
HERMES_EXTERNAL_TOOL_IDS = (
    "arxiv",
    "pubmed",
    "search_web",
    "semantic_scholar",
    "stack_exchange",
    "wikipedia",
    "wikidata",
    "yahoo_finance_news",
)
HERMES_RESEARCH_TOOL_IDS = frozenset(HERMES_BASE_TOOL_IDS + HERMES_EXTERNAL_TOOL_IDS + HERMES_BROWSER_TOOL_IDS)
_SECRET_KEYS = frozenset({"api_key", "token", "secret", "password", "authorization", "credentials"})


def _reject_secrets(value: Any, path: str = "config") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).lower()
            if normalized in _SECRET_KEYS or normalized.endswith(("_api_key", "_token", "_secret", "_password")):
                raise ValueError(f"Hermes definitions cannot persist credentials: {path}.{key}")
            _reject_secrets(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_secrets(child, f"{path}[{index}]")


def resolve_hermes_profile(spec: Mapping[str, Any]) -> dict[str, Any]:
    config = spec.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("Hermes definitions require config")
    _reject_secrets(config)
    configured_tools = set(str(item) for item in config.get("allowed_tool_ids") or [])
    unknown_tools = configured_tools - HERMES_RESEARCH_TOOL_IDS
    if unknown_tools:
        raise ValueError(f"Hermes definitions contain unsupported research tools: {', '.join(sorted(unknown_tools))}")
    external_enabled = bool(config.get("use_web_search", False))
    browser_mode = str(config.get("browser_access_mode") or "").strip()
    if browser_mode not in {"off", "ask", "on"}:
        raise ValueError("task_configuration_invalid")
    browser_enabled = browser_mode != "off"
    permitted = set(HERMES_BASE_TOOL_IDS)
    if external_enabled:
        permitted.update(HERMES_EXTERNAL_TOOL_IDS)
    if browser_enabled:
        permitted.update(HERMES_BROWSER_TOOL_IDS)
    tools = tuple(sorted(configured_tools & permitted))
    runtime_profile = HERMES_EXTERNAL_PROFILE if external_enabled else HERMES_OFFLINE_PROFILE
    skills = tuple(sorted(set(str(item) for item in config.get("skills") or [])))
    profile = {
        "instructions": str(config.get("system_prompt") or ""),
        "mcp": {
            "server": str(config.get("mcp_server") or ""),
            "allowed_tool_ids": list(tools),
            "runtime_profile": runtime_profile,
        },
        "model_policy": {"model": str(config.get("model") or ""), "provider": config.get("provider")},
        "skills": {"enabled": list(skills)},
        "memory": {"persistent": bool(config.get("allow_persistent_memory", False))},
        "delegation": {"enabled": bool(config.get("allow_subagents", False))},
        "limits": {
            "max_output_chars": configured_budget_value(config, "max_output_chars", "hermes"),
            "max_duration_seconds": configured_budget_value(config, "max_duration_seconds", "hermes"),
            "max_event_count": configured_budget_value(config, "max_event_count", "hermes"),
        },
        "context_window": int(config.get("context_window") or 0) or None,
        "task_policy": dict(config.get("task_policy") or {}),
    }
    canonical = json.dumps(profile, sort_keys=True, separators=(",", ":"))
    return {**profile, "profile_id": hashlib.sha256(canonical.encode()).hexdigest()}
