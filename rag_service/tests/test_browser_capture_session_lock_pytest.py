import asyncio

import pytest

from browser_capture.service.session_lock import (
    BrowserSessionBusy,
    _BROWSER_SESSION_LOCK,
    _with_browser_session_lock,
)


@pytest.mark.asyncio
async def test_with_browser_session_lock_raises_browser_session_busy_when_held(monkeypatch):
    monkeypatch.setattr(
        "browser_capture.service.session_lock.BROWSER_SESSION_LOCK_TIMEOUT_SECONDS",
        0.05,
    )
    await _BROWSER_SESSION_LOCK.acquire()
    try:
        with pytest.raises(BrowserSessionBusy):
            await _with_browser_session_lock(lambda: asyncio.sleep(0))
    finally:
        _BROWSER_SESSION_LOCK.release()