"""Ephemeral storage for MCP tool PNG payloads too large for canonical tool JSON."""

from __future__ import annotations

from typing import Any

_STORE: dict[tuple[str, str], list[dict[str, Any]]] = {}


def store_mcp_images(*, run_id: str | None, tool_call_id: str | None, images: list[dict[str, Any]]) -> None:
    key = (str(run_id or ""), str(tool_call_id or ""))
    if not key[1] or not images:
        return
    _STORE[key] = [dict(item) for item in images]


def pop_mcp_images(*, run_id: str | None, tool_call_id: str | None) -> list[dict[str, Any]]:
    key = (str(run_id or ""), str(tool_call_id or ""))
    return list(_STORE.pop(key, ()))


def clear_mcp_image_store_for_tests() -> None:
    _STORE.clear()


__all__ = ["clear_mcp_image_store_for_tests", "pop_mcp_images", "store_mcp_images"]