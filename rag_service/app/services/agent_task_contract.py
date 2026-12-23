"""Fail-closed validation for stored Deep Research task configuration."""

from __future__ import annotations

from typing import Any, Mapping

_WEB_SEARCH_MODES = frozenset({"off", "ask", "on"})
_BROWSER_ACCESS_MODES = frozenset({"off", "ask", "on"})
_PACKING_RATIO_KEYS = (
    "usable_ratio",
    "recent_ratio",
    "semantic_ratio",
    "durable_memory_ratio",
    "document_ratio",
    "memory_expanded_ratio",
)


def _is_open_unit_ratio(value: Any) -> bool:
    return isinstance(value, (int, float)) and value == value and 0 < float(value) <= 1


def _validate_context_budget(config: Mapping[str, Any]) -> list[str]:
    budget = config.get("context_budget")
    if budget is None:
        return []
    if not isinstance(budget, Mapping):
        return ["configuration.context_budget"]
    missing: list[str] = []
    for key in _PACKING_RATIO_KEYS:
        if not _is_open_unit_ratio(budget.get(key)):
            missing.append(f"configuration.context_budget.{key}")
    if missing:
        return missing
    slice_sum = sum(float(budget[key]) for key in _PACKING_RATIO_KEYS if key != "usable_ratio")
    if slice_sum > 1:
        missing.append("configuration.context_budget.prefetch_slice_sum")
    return missing


def validate_task_contract(task: Any) -> dict[str, Any] | None:
    """Return contract_error dict when invalid, else None."""

    missing_fields: list[str] = []
    for field in ("id", "thread_id", "workflow_id", "objective", "status"):
        value = getattr(task, field, None)
        if value is None or (isinstance(value, str) and not str(value).strip()):
            missing_fields.append(field)
    version = getattr(task, "version", None)
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        missing_fields.append("version")
    workflow_id = str(getattr(task, "workflow_id", "") or "").strip()
    if not workflow_id:
        missing_fields.append("workflow_id")
    config = getattr(task, "config_json", None) or {}
    if not isinstance(config, Mapping):
        missing_fields.append("configuration")
        config = {}
    else:
        config = dict(config)
    llm_model = str(config.get("llm_model") or "").strip()
    if not llm_model:
        missing_fields.append("configuration.llm_model")
    context_window = config.get("context_window")
    if not isinstance(context_window, int) or isinstance(context_window, bool) or context_window < 2048:
        missing_fields.append("configuration.context_window")
    web_mode = str(config.get("web_search_mode") or "").strip()
    if web_mode not in _WEB_SEARCH_MODES:
        missing_fields.append("configuration.web_search_mode")
    browser_mode = str(config.get("browser_access_mode") or "").strip()
    if browser_mode not in _BROWSER_ACCESS_MODES:
        missing_fields.append("configuration.browser_access_mode")
    if config.get("context_budget") is not None:
        missing_fields.extend(_validate_context_budget(config))
    if missing_fields:
        deduped = list(dict.fromkeys(missing_fields))
        return {
            "code": "task_configuration_invalid",
            "message": "This Deep Research task has invalid or missing configuration.",
            "missing_fields": deduped,
        }
    return None


def apply_task_contract_fields(payload: dict[str, Any], task: Any) -> dict[str, Any]:
    error = validate_task_contract(task)
    if error is not None:
        payload["contract_status"] = "invalid"
        payload["contract_error"] = error
    return payload


def require_valid_task_contract(task: Any) -> None:
    from fastapi import HTTPException

    error = validate_task_contract(task)
    if error is not None:
        raise HTTPException(status_code=409, detail=error)