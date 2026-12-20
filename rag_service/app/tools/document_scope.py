"""Thread-scoped document lookup shared by retrieval and PDF vision tools."""

from __future__ import annotations

import logging
from typing import Any

from app.tools.context import ToolInvocationContext
from app.tools.services import DefaultToolServices, get_tool_services

logger = logging.getLogger(__name__)


def _resolve_requested_document_id(requested: str, lookup: dict[str, Any]) -> str | None:
    if requested in lookup:
        return requested
    wanted = str(requested or "").strip().casefold()
    if not wanted:
        return None
    matches = [
        file_hash
        for file_hash, meta in lookup.items()
        if isinstance(meta, dict) and str(meta.get("file_name") or "").strip().casefold() == wanted
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise PermissionError(
            "Multiple thread documents share that file name; pass document_id as the file_hash instead"
        )
    return None


async def scoped_files(
    context: ToolInvocationContext,
    requested: str | None = None,
    services: DefaultToolServices | None = None,
) -> tuple[dict[str, Any], list[str]]:
    lookup = await (services or get_tool_services()).document_lookup(context.thread_id or "")
    if requested:
        resolved = _resolve_requested_document_id(requested, lookup)
        if resolved is None:
            known = sorted(lookup.keys())
            logger.warning(
                "document scope mismatch | thread_id=%s requested_prefix=%s known_count=%s known_prefixes=%s",
                context.thread_id or "",
                (requested or "")[:6],
                len(known),
                [item[:6] for item in known[:8]],
            )
            raise PermissionError("The requested document is not linked to this thread")
        return lookup, [resolved]
    return lookup, list(lookup.keys())


async def ensure_document_in_thread(
    context: ToolInvocationContext,
    document_id: str,
    *,
    services: DefaultToolServices | None = None,
) -> None:
    """Reject document_id values that are not linked to the invocation thread."""
    await scoped_files(context, document_id, services)


__all__ = ["ensure_document_in_thread", "scoped_files"]