"""Derive authoritative web/browser permission modes."""

from __future__ import annotations

from typing import Any, Mapping


def derive_web_search_mode(
    *,
    web_search_mode: Any = None,
    hitl_web_approval: Any = None,
    use_web_search: Any = None,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Prefer explicit web_search_mode; otherwise derive ask/on/off."""

    config = config or {}
    for source in (web_search_mode, config.get("web_search_mode")):
        if source in {"on", "off", "ask"}:
            return str(source)
    hitl = hitl_web_approval if hitl_web_approval is not None else config.get("hitl_web_approval")
    if hitl:
        return "ask"
    use = use_web_search if use_web_search is not None else config.get("use_web_search")
    if use:
        return "on"
    return "off"


def resolve_browser_access_mode(
    *,
    browser_access_mode: Any = None,
    config: Mapping[str, Any] | None = None,
) -> str:
    """Resolve frozen browser_access_mode; fail closed when missing or unknown."""

    config = config or {}
    for source in (browser_access_mode, config.get("browser_access_mode")):
        if source in {"on", "off", "ask"}:
            return str(source)
        if source not in (None, ""):
            raise ValueError("task_configuration_invalid")
    raise ValueError("task_configuration_invalid")


def frozen_task_browser_permissions(
    config_json: Mapping[str, Any] | None,
) -> tuple[str, bool]:
    """Frozen task config_json; missing or unknown mode raises task_configuration_invalid."""

    mode = resolve_browser_access_mode(config=config_json or {})
    return mode, mode != "off"