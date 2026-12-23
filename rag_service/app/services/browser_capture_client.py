"""HTTP client for the shared browser-capture container."""

from __future__ import annotations

import os
from typing import Any, Mapping

import httpx

CAPTURE_SERVICE_URL = os.environ.get("CAPTURE_SERVICE_URL", "http://browser-capture:8080").rstrip("/")


class BrowserCaptureClientError(RuntimeError):
    def __init__(self, code: str, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _extract_detail(response: httpx.Response) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        return {"message": response.text or response.reason_phrase}
    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, dict):
            return detail
        if detail is not None:
            return {"message": str(detail)}
        return payload
    return {"message": str(payload)}


def _raise_transport_error(exc: Exception) -> None:
    if isinstance(exc, BrowserCaptureClientError):
        raise exc
    if isinstance(exc, httpx.RequestError):
        raise BrowserCaptureClientError("browser_capture_unavailable", str(exc)) from exc
    raise exc


def _raise_status_error(response: httpx.Response, *, default_code: str) -> None:
    detail = _extract_detail(response)
    code = str(detail.get("code") or default_code)
    if response.status_code >= 500 and code == default_code:
        code = "browser_capture_unavailable"
    raise BrowserCaptureClientError(
        code,
        str(detail.get("message") or detail),
        status_code=response.status_code,
    )


async def capture_navigate(url: str, *, timeout: float = 90.0) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{CAPTURE_SERVICE_URL}/navigate",
                json={"url": url},
                timeout=timeout,
            )
    except Exception as exc:
        _raise_transport_error(exc)
    if response.is_error:
        _raise_status_error(response, default_code="browser_navigate_failed")
    return response.json()


async def capture_read_page(*, timeout: float = 60.0) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{CAPTURE_SERVICE_URL}/read", timeout=timeout)
    except Exception as exc:
        _raise_transport_error(exc)
    if response.is_error:
        _raise_status_error(response, default_code="browser_read_failed")
    return response.json()


async def capture_current_page(*, timeout: float = 120.0) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(f"{CAPTURE_SERVICE_URL}/capture", timeout=timeout)
    except Exception as exc:
        _raise_transport_error(exc)
    if response.is_error:
        _raise_status_error(response, default_code="browser_capture_failed")
    capture = response.json()
    capture["pdf_path"] = f"/captures/{capture['file_hash']}.pdf"
    return capture


async def pelorus_state(*, timeout: float = 30.0) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{CAPTURE_SERVICE_URL}/pelorus/state", timeout=timeout)
    except Exception as exc:
        _raise_transport_error(exc)
    if response.is_error:
        _raise_status_error(response, default_code="pelorus_unavailable")
    return response.json()


async def pelorus_screenshot(*, timeout: float = 45.0) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{CAPTURE_SERVICE_URL}/pelorus/screenshot", timeout=timeout)
    except Exception as exc:
        _raise_transport_error(exc)
    if response.is_error:
        _raise_status_error(response, default_code="pelorus_unavailable")
    return response.json()


async def pelorus_control(body: Mapping[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                f"{CAPTURE_SERVICE_URL}/pelorus/control",
                json=dict(body),
                timeout=timeout,
            )
    except Exception as exc:
        _raise_transport_error(exc)
    if response.is_error:
        _raise_status_error(response, default_code="pelorus_control_failed")
    return response.json()