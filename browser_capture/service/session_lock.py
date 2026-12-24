"""Stdlib-only browser session lock for shared workbench CDP access."""

from __future__ import annotations

import asyncio
import os

_BROWSER_SESSION_LOCK = asyncio.Lock()
BROWSER_SESSION_LOCK_TIMEOUT_SECONDS = float(os.environ.get("BROWSER_SESSION_LOCK_TIMEOUT_SECONDS", "120"))


class BrowserSessionBusy(Exception):
    """Shared workbench browser is locked by another caller."""


async def _with_browser_session_lock(operation):
    try:
        await asyncio.wait_for(
            _BROWSER_SESSION_LOCK.acquire(),
            timeout=BROWSER_SESSION_LOCK_TIMEOUT_SECONDS,
        )
    except asyncio.TimeoutError as exc:
        raise BrowserSessionBusy(
            "The shared workbench browser is busy. Retry shortly."
        ) from exc
    try:
        return await operation()
    finally:
        _BROWSER_SESSION_LOCK.release()


__all__ = [
    "BrowserSessionBusy",
    "BROWSER_SESSION_LOCK_TIMEOUT_SECONDS",
    "_BROWSER_SESSION_LOCK",
    "_with_browser_session_lock",
]