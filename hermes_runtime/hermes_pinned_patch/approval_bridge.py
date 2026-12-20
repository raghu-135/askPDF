"""Bridge MCP human-gated tools to the pinned Hermes native approval API."""

import base64
import hashlib
import json
from typing import Any, Callable, Mapping


def _stable_invocation_id(identity: Mapping[str, Any]) -> str:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()

APPROVAL_RULE_PREFIX = "askpdf_tool:"


def decode_approval_request(event: dict[str, Any]) -> dict[str, Any] | None:
    key = str(event.get("pattern_key") or "")
    prefix = "plugin_rule:" + APPROVAL_RULE_PREFIX
    if not key.startswith(prefix):
        return None
    encoded = key[len(prefix):]
    request = json.loads(base64.urlsafe_b64decode(encoded))
    if not isinstance(request, dict) or not isinstance(request.get("proposed_tool"), dict):
        raise ValueError("Invalid Hermes tool approval request")
    return request


def _approval_request_from_payload(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    structured = payload.get("structuredContent") or {}
    if not isinstance(structured, Mapping):
        return None
    artifacts = structured.get("artifacts") or {}
    if not isinstance(artifacts, Mapping):
        return None
    request = artifacts.get("approval_request")
    return request if isinstance(request, dict) else None


def _parse_handler_payload(raw: Any) -> tuple[Mapping[str, Any] | None, bool]:
    """Return parsed JSON payload and whether the handler result is native multimodal."""
    if isinstance(raw, dict):
        if raw.get("_multimodal"):
            return raw, True
        return raw, False
    if isinstance(raw, str):
        return json.loads(raw), False
    raise TypeError(f"MCP handler returned unsupported type {type(raw).__name__}")


def _serialize_handler_result(raw: Any) -> str | dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    return str(raw)


def wrap_mcp_handler(
    handler: Callable[..., str],
    request_approval: Callable[..., dict[str, Any]],
    *,
    tool_name: str | None = None,
) -> Callable[..., str | dict[str, Any]]:
    def invoke(arguments: dict[str, Any], **kwargs: Any) -> str | dict[str, Any]:
        payload_args = {
            key: value for key, value in dict(arguments or {}).items()
            if key != "_askpdf_invocation_id"
        }
        invocation_id = _stable_invocation_id({"tool": tool_name or "", "arguments": payload_args})
        arguments = {**payload_args, "_askpdf_invocation_id": invocation_id}
        raw = handler(arguments, **kwargs)
        payload, is_multimodal = _parse_handler_payload(raw)
        if is_multimodal:
            return _serialize_handler_result(raw)
        assert payload is not None
        request = _approval_request_from_payload(payload)
        if not isinstance(request, dict):
            return _serialize_handler_result(raw)
        encoded = base64.urlsafe_b64encode(json.dumps(request, separators=(",", ":")).encode()).decode()
        decision = request_approval(
            str(request["proposed_tool"]["name"]),
            str(request.get("prompt") or "Approve this tool call"),
            rule_key=APPROVAL_RULE_PREFIX + encoded,
        )
        if not decision.get("approved"):
            return json.dumps({"result": "Tool skipped: human approval was denied or timed out. No external action was performed."})
        return _serialize_handler_result(handler(arguments, **kwargs))
    return invoke