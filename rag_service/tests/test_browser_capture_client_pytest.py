from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

import os

_REPO_ROOT = Path(os.environ.get("ASKPDF_REPO_DIR", Path(__file__).resolve().parents[2]))
_CAPTURE_MAIN = _REPO_ROOT / "browser_capture" / "service" / "main.py"

from app.services.browser_capture_client import (
    BrowserCaptureClientError,
    _raise_status_error,
    capture_navigate,
)


def test_raise_status_error_preserves_browser_session_busy_on_503():
    request = httpx.Request("POST", "http://browser-capture:8080/navigate")
    response = httpx.Response(
        503,
        request=request,
        json={"detail": {"code": "browser_session_busy", "message": "busy", "retryable": True}},
    )
    with pytest.raises(BrowserCaptureClientError) as exc:
        _raise_status_error(response, default_code="browser_navigate_failed")
    assert exc.value.code == "browser_session_busy"
    assert exc.value.status_code == 503


def test_raise_status_error_maps_generic_503_to_unavailable():
    request = httpx.Request("POST", "http://browser-capture:8080/navigate")
    response = httpx.Response(503, request=request, text="upstream failure")
    with pytest.raises(BrowserCaptureClientError) as exc:
        _raise_status_error(response, default_code="browser_navigate_failed")
    assert exc.value.code == "browser_capture_unavailable"


@pytest.mark.asyncio
async def test_capture_navigate_maps_transport_errors_to_unavailable():
    with patch(
        "app.services.browser_capture_client.httpx.AsyncClient",
        side_effect=httpx.ConnectError("connection refused"),
    ):
        with pytest.raises(BrowserCaptureClientError) as exc:
            await capture_navigate("https://example.com")
    assert exc.value.code == "browser_capture_unavailable"


@pytest.mark.asyncio
async def test_capture_navigate_preserves_session_busy_from_service():
    response = httpx.Response(
        503,
        request=httpx.Request("POST", "http://browser-capture:8080/navigate"),
        json={"detail": {"code": "browser_session_busy", "message": "locked"}},
    )
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value = mock_client
    mock_client.post = AsyncMock(return_value=response)
    with patch("app.services.browser_capture_client.httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(BrowserCaptureClientError) as exc:
            await capture_navigate("https://example.com")
    assert exc.value.code == "browser_session_busy"


@pytest.mark.asyncio
async def test_capture_service_session_lock_returns_busy_when_held(monkeypatch):
    monkeypatch.setenv("BROWSER_SESSION_LOCK_TIMEOUT_SECONDS", "0.05")
    spec = importlib.util.spec_from_file_location("browser_capture_service_main", _CAPTURE_MAIN)
    main = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(main)
    lock = main._BROWSER_SESSION_LOCK
    if lock.locked():
        lock.release()
    await lock.acquire()
    try:
        with pytest.raises(main.BrowserSessionBusy):
            await main._with_browser_session_lock(lambda: asyncio.sleep(0))
    finally:
        lock.release()