"""Ephemeral storage for MCP tool PNG payloads too large for canonical tool JSON."""

from __future__ import annotations

from typing import Any, Sequence

_STORE: dict[tuple[str, str], list[dict[str, Any]]] = {}
_MAX_TRACKED_RUNS = 256


def _normalize_run_id(run_id: str | None) -> str:
    return str(run_id or "").strip()


def _normalize_tool_call_id(tool_call_id: str | None) -> str:
    return str(tool_call_id or "").strip()


def store_mcp_images(*, run_id: str | None, tool_call_id: str | None, images: list[dict[str, Any]]) -> None:
    run_key = _normalize_run_id(run_id)
    call_key = _normalize_tool_call_id(tool_call_id)
    if not call_key or not images:
        return
    _STORE[(run_key, call_key)] = [dict(item) for item in images]
    _evict_run_if_needed()


def get_mcp_images(*, run_id: str | None, tool_call_id: str | None) -> list[dict[str, Any]]:
    """Non-destructive read of stored MCP images for a tool call."""
    key = (_normalize_run_id(run_id), _normalize_tool_call_id(tool_call_id))
    stored = _STORE.get(key)
    if not stored:
        return []
    return [dict(item) for item in stored]


def pop_mcp_images(*, run_id: str | None, tool_call_id: str | None) -> list[dict[str, Any]]:
    key = (_normalize_run_id(run_id), _normalize_tool_call_id(tool_call_id))
    return list(_STORE.pop(key, ()))


def clear_mcp_images_for_run(run_id: str | None) -> None:
    run_key = _normalize_run_id(run_id)
    if not run_key:
        return
    for key in [item for item in _STORE if item[0] == run_key]:
        _STORE.pop(key, None)


def clear_mcp_images_for_tool_calls(run_id: str | None, tool_call_ids: Sequence[str]) -> None:
    """Drop stored MCP images for specific tool calls (safe for parallel subagents sharing a run)."""
    run_key = _normalize_run_id(run_id)
    if not run_key:
        return
    for tool_call_id in tool_call_ids:
        call_key = _normalize_tool_call_id(tool_call_id)
        if call_key:
            _STORE.pop((run_key, call_key), None)


def clear_mcp_image_store_for_tests() -> None:
    _STORE.clear()


def _evict_run_if_needed() -> None:
    run_ids = {run for run, _call in _STORE}
    if len(run_ids) <= _MAX_TRACKED_RUNS:
        return
    for run in sorted(run_ids)[: len(run_ids) - _MAX_TRACKED_RUNS]:
        clear_mcp_images_for_run(run)


__all__ = [
    "clear_mcp_image_store_for_tests",
    "clear_mcp_images_for_run",
    "clear_mcp_images_for_tool_calls",
    "get_mcp_images",
    "pop_mcp_images",
    "store_mcp_images",
]