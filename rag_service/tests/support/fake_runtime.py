"""Small HTTP runtime double for control-plane tests.

This deliberately implements the wire contract, rather than importing any
LangGraph runtime code. Tests can override individual responses with
``responses`` while still exercising the real HTTP adapter and serializers.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import httpx

from runtime_protocol.protocol import json_envelope


def _runtime_capabilities() -> dict[str, Any]:
    """Capabilities LangGraph task flows need in control-plane HTTP tests."""

    native = {"support": "native", "owner": "runtime", "enabled": True}
    conditional = {"support": "conditional", "owner": "runtime", "enabled": True}
    return {
        "operations": {
            "run.start": dict(native),
            "run.resume": dict(conditional),
            "run.cancel": dict(conditional),
            "run.cleanup": dict(conditional),
            "run.approval.respond": dict(conditional),
        },
        "features": {},
        "deployment": {"runtime_available": True, "checkpoint_available": True},
        "behavior": {
            "continuation_semantics": "same_run_safe_boundary",
            "usage_accounting_owner": "runtime",
            "preserves_run_id": True,
            "artifact_inheritance": "valid_artifacts",
            "supports_orchestration_delta": True,
            "required_input_fields": [],
            "supports_pause_resume": True,
            "supports_course_correction": True,
            "budget_boundary_owner": "runtime",
            "grounding_owner": "runtime",
        },
    }


def _envelope(result: Mapping[str, Any]) -> dict[str, Any]:
    return json_envelope(status="ok", result=dict(result))


class FakeRuntimeServer:
    def __init__(
        self,
        responses: Mapping[str, Any] | None = None,
        *,
        runtime_capabilities: Mapping[str, Any] | None = None,
    ) -> None:
        self.responses = dict(responses or {})
        self._runtime_capabilities = (
            dict(runtime_capabilities) if runtime_capabilities is not None else _runtime_capabilities()
        )
        self.requests: list[httpx.Request] = []
        self.events: dict[str, list[dict[str, Any]]] = {}

    def _default(self, request: httpx.Request, body: Mapping[str, Any]) -> dict[str, Any]:
        path = request.url.path
        if path in {"/startupz", "/readyz"}:
            return {"status": "ok", "checks": {}}
        if path == "/v1/capabilities":
            return _envelope({"capabilities": self._runtime_capabilities})
        if path == "/v1/validate":
            return _envelope({"validation": {"valid": True, "issues": [], "diagnostics": {}}})
        if path == "/v1/resolve":
            spec = body.get("spec") if isinstance(body, Mapping) else {}
            config = dict(spec.get("config") or {}) if isinstance(spec, Mapping) else {}
            config.setdefault("use_reranker", False)
            config.setdefault("allowed_tool_ids", [])
            return _envelope({"resolved_spec": {"config": config}})
        if path == "/v1/catalog":
            return _envelope({"catalog": {"framework": "langgraph", "builder_id": "langgraph_graph"}})
        if path == "/v1/prompt-preview":
            return _envelope({"prompt": "fake runtime prompt"})
        if path.endswith("/events"):
            return _envelope({"events": self.events.get(str(body.get("run_id") or request.url.path), [])})
        if path.endswith("/inspect"):
            return _envelope({"state": {}})
        if path.endswith("/pause"):
            return _envelope({"status": "pause_requested"})
        if path.endswith("/cancel"):
            return _envelope({"status": "cancelled"})
        if request.method == "DELETE" and path.startswith("/v1/runs/"):
            run_id = path.rsplit("/", 1)[-1]
            return _envelope({
                "run_id": run_id,
                "status": "cleaned",
                "checkpoint": {"status": "not_bound"},
                "execution_store": {"status": "cleaned"},
            })
        if path.endswith("/continue") or path.endswith("/resume") or path.endswith("/retry"):
            return _envelope({"status": "completed", "output": {}})
        if path.endswith("/start"):
            return _envelope({"status": "completed", "output": {}})
        return _envelope({})

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        try:
            body = json.loads(request.content or b"{}")
        except (TypeError, ValueError):
            body = {}
        try:
            response = self.responses.get(request.url.path)
            if callable(response):
                response = response(request, body)
            if response is None:
                response = self._default(request, body)
            if isinstance(response, httpx.Response):
                return response
            return httpx.Response(200, json=response, request=request)
        except Exception as exc:
            return httpx.Response(
                500,
                json=json_envelope(
                    status="error",
                    error={"code": "fake_runtime_error", "safe_message": str(exc), "retryable": False},
                ),
                request=request,
            )

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler), base_url="http://fake-langgraph-runtime")