"""Shared helpers for MCP tool image blocks and OpenAI-compatible multimodal messages."""

from __future__ import annotations

import base64
import copy
import re
from typing import Any, Mapping, Sequence

MCP_MEDIA_ARTIFACT_KEY = "mcp_media_blocks"
MCP_MEDIA_DESCRIPTOR_KEY = "mcp_media"
_RUNTIME_VISION_DOWNGRADES: set[str] = set()


def minimal_probe_png_data_uri() -> str:
    """Return a minimal 32×32 PNG as a data URI for vision capability probing."""
    # 32×32 8-bit grayscale PNG (some VL providers reject 1×1 probes with HTTP 400)
    raw = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAAAAABWESUoAAAAFklEQVR42mNoIAAYRhWMKhhVMFIVAABCAAAfN5c2AAAAAABJRU5ErkJggg=="
    )
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def png_image_block(
    *,
    data_base64: str,
    detail: str = "auto",
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    uri = data_base64 if data_base64.startswith("data:") else f"data:image/png;base64,{data_base64}"
    block: dict[str, Any] = {"type": "image_url", "image_url": {"url": uri, "detail": detail}}
    if meta:
        block["meta"] = dict(meta)
    return block


def mcp_image_content_block(*, data_base64: str, mime_type: str = "image/png") -> dict[str, Any]:
    return {"type": "image", "mimeType": mime_type, "data": data_base64}


def extract_mcp_transport_content_blocks(content: Sequence[Any] | None) -> tuple[str, list[dict[str, Any]]]:
    """Split MCP CallToolResult-style content into text and image blocks."""
    text_parts: list[str] = []
    images: list[dict[str, Any]] = []
    for item in content or ():
        if isinstance(item, Mapping):
            block_type = str(item.get("type") or "")
            if block_type == "text":
                text_parts.append(str(item.get("text") or ""))
                continue
            if block_type == "image":
                data = item.get("data")
                if isinstance(data, str) and data.strip():
                    images.append({
                        "mime_type": str(item.get("mimeType") or item.get("mime_type") or "image/png"),
                        "data_base64": data.strip(),
                    })
                continue
        item_type = getattr(item, "type", None)
        if item_type == "text":
            text_parts.append(str(getattr(item, "text", "") or ""))
        elif item_type == "image":
            data = getattr(item, "data", None)
            if isinstance(data, str) and data.strip():
                images.append({
                    "mime_type": str(getattr(item, "mimeType", None) or getattr(item, "mime_type", None) or "image/png"),
                    "data_base64": data.strip(),
                })
    return "".join(text_parts), images


def attach_mcp_media_artifact(
    artifacts: Mapping[str, Any] | None,
    *,
    images: Sequence[Mapping[str, Any]],
    descriptors: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    merged = dict(artifacts or {})
    if images:
        merged[MCP_MEDIA_ARTIFACT_KEY] = [dict(item) for item in images]
    if descriptors:
        merged[MCP_MEDIA_DESCRIPTOR_KEY] = [dict(item) for item in descriptors]
    return merged


def pop_mcp_media_from_artifacts(artifacts: Mapping[str, Any] | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    merged = dict(artifacts or {})
    raw_blocks = merged.pop(MCP_MEDIA_ARTIFACT_KEY, None)
    merged.pop(MCP_MEDIA_DESCRIPTOR_KEY, None)
    images: list[dict[str, Any]] = []
    if isinstance(raw_blocks, list):
        for block in raw_blocks:
            if not isinstance(block, Mapping):
                continue
            data = block.get("data_base64") or block.get("data")
            if isinstance(data, str) and data.strip():
                images.append({
                    "mime_type": str(block.get("mime_type") or block.get("mimeType") or "image/png"),
                    "data_base64": data.strip(),
                    "meta": dict(block.get("meta") or {}) if isinstance(block.get("meta"), Mapping) else {},
                })
    return merged, images


def build_mcp_call_content(
    text: str,
    images: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [{"type": "text", "text": text or ""}]
    for image in images:
        data = image.get("data_base64") or image.get("data")
        if not isinstance(data, str) or not data.strip():
            continue
        blocks.append(mcp_image_content_block(
            data_base64=data.strip(),
            mime_type=str(image.get("mime_type") or image.get("mimeType") or "image/png"),
        ))
    return blocks


def openai_multimodal_blocks(
    text: str,
    images: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    if text:
        blocks.append({"type": "text", "text": text})
    for image in images:
        data = image.get("data_base64") or image.get("data")
        if not isinstance(data, str) or not data.strip():
            continue
        mime = str(image.get("mime_type") or image.get("mimeType") or "image/png")
        if mime != "image/png":
            continue
        meta = image.get("meta") if isinstance(image.get("meta"), Mapping) else {}
        blocks.append(png_image_block(data_base64=data.strip(), meta=meta))
    return blocks or [{"type": "text", "text": ""}]


def _message_content(message: Any) -> Any:
    if isinstance(message, Mapping):
        return message.get("content")
    return getattr(message, "content", None)


def _set_message_content(message: Any, content: Any) -> None:
    if isinstance(message, dict):
        message["content"] = content
        return
    setattr(message, "content", content)


def _copy_message(message: Any) -> Any:
    if isinstance(message, Mapping):
        return dict(message)
    return copy.copy(message)


def _content_blocks(content: Any) -> list[dict[str, Any]] | None:
    """Normalize LangChain/OpenAI list content and Hermes ``_multimodal`` envelopes."""
    if isinstance(content, list):
        return [block for block in content if isinstance(block, Mapping)]
    if isinstance(content, Mapping) and content.get("_multimodal"):
        inner = content.get("content")
        if isinstance(inner, list):
            return [block for block in inner if isinstance(block, Mapping)]
    return None


def message_content_has_image_blocks(content: Any) -> bool:
    blocks = _content_blocks(content)
    if not blocks:
        return False
    return any(block.get("type") in {"image_url", "image", "input_image"} for block in blocks)


def sanitize_content_blocks_for_provider(blocks: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Remove askPDF-only metadata before sending to strict OpenAI-compatible providers."""
    cleaned: list[dict[str, Any]] = []
    for block in blocks:
        item = dict(block)
        item.pop("meta", None)
        if item.get("type") == "image_url" and isinstance(item.get("image_url"), Mapping):
            image_url = dict(item["image_url"])
            image_url.pop("meta", None)
            item["image_url"] = image_url
        cleaned.append(item)
    return cleaned


def sanitize_messages_for_provider(messages: Sequence[Any]) -> list[Any]:
    """Shallow-copy messages and strip provider-unknown keys from multimodal blocks."""
    sanitized: list[Any] = []
    for message in messages:
        content = _message_content(message)
        blocks = _content_blocks(content)
        if not blocks:
            sanitized.append(message)
            continue
        updated = _copy_message(message)
        if isinstance(content, Mapping) and content.get("_multimodal"):
            envelope = dict(content)
            envelope["content"] = sanitize_content_blocks_for_provider(blocks)
            _set_message_content(updated, envelope)
        else:
            _set_message_content(updated, sanitize_content_blocks_for_provider(blocks))
        sanitized.append(updated)
    return sanitized


def _rewrite_message_content(message: Any, *, placeholder: str) -> Any:
    content = _message_content(message)
    blocks = _content_blocks(content)
    updated = _copy_message(message)
    if blocks is not None:
        text_only = [block for block in blocks if block.get("type") == "text"]
        new_blocks: list[dict[str, Any]]
        if text_only:
            new_blocks = [dict(block) for block in text_only]
            new_blocks.append({"type": "text", "text": placeholder})
        else:
            new_blocks = [{"type": "text", "text": placeholder}]
        if isinstance(content, Mapping) and content.get("_multimodal"):
            envelope = dict(content)
            envelope["content"] = new_blocks
            if not text_only and envelope.get("text_summary"):
                envelope["text_summary"] = placeholder
            _set_message_content(updated, envelope)
        else:
            _set_message_content(updated, new_blocks)
        return updated
    _set_message_content(updated, placeholder)
    return updated


def strip_image_blocks_from_messages(messages: Sequence[Any]) -> list[Any]:
    """Return a shallow-copied message list with image blocks replaced by placeholders."""
    cleaned: list[Any] = []
    for message in messages:
        content = _message_content(message)
        if not message_content_has_image_blocks(content):
            cleaned.append(message)
            continue
        placeholder = _image_placeholder_from_content(content)
        cleaned.append(_rewrite_message_content(message, placeholder=placeholder))
    return cleaned


def _image_placeholder_from_content(content: Any) -> str:
    blocks = _content_blocks(content)
    if blocks:
        notes: list[str] = []
        for block in blocks:
            if block.get("type") == "image_url":
                meta = block.get("meta") if isinstance(block.get("meta"), Mapping) else {}
                image_url = block.get("image_url") if isinstance(block.get("image_url"), Mapping) else {}
                if not meta and isinstance(image_url.get("meta"), Mapping):
                    meta = image_url.get("meta")
                notes.append(_format_media_placeholder(meta))
            elif block.get("type") in {"image", "input_image"}:
                meta = block.get("meta") if isinstance(block.get("meta"), Mapping) else {}
                notes.append(_format_media_placeholder(meta))
        if notes:
            return "; ".join(notes)
    return "[Earlier PDF page image omitted from context to save vision tokens.]"


def _format_media_placeholder(meta: Mapping[str, Any]) -> str:
    document_id = str(meta.get("document_id") or "").strip()
    page = meta.get("page")
    asset_id = str(meta.get("asset_id") or "").strip()
    parts = ["[PDF page image removed from context"]
    if document_id:
        parts.append(f"document_id={document_id}")
    if page is not None:
        parts.append(f"page={page}")
    if asset_id:
        parts.append(f"asset_id={asset_id}")
    return " ".join(parts) + "]"


_VISION_REJECT_RE = re.compile(
    r"("
    r"does not support(?:\s+\w+){0,4}\s+image|"
    r"image(?:_url)?\s+(?:input\s+)?not supported|"
    r"unsupported\s+modalit|"
    r"multimodal(?:\s+\w+){0,3}\s+not supported|"
    r"vision\s+(?:is\s+)?not supported|"
    r"text[- ]only(?:\s+model)?|"
    r"supports?\s+only\s+text"
    r")",
    re.IGNORECASE,
)


def mark_runtime_vision_downgrade(model_name: str) -> None:
    model = str(model_name or "").strip()
    if model:
        _RUNTIME_VISION_DOWNGRADES.add(model)


def runtime_vision_downgraded(model_name: str) -> bool:
    return str(model_name or "").strip() in _RUNTIME_VISION_DOWNGRADES


def compact_message_images(messages: Sequence[Any], *, keep_last: int = 1) -> list[Any]:
    """Replace older multimodal image blocks with concise placeholders."""
    if keep_last < 0:
        keep_last = 0
    image_indexes = [
        index
        for index, message in enumerate(messages)
        if message_content_has_image_blocks(_message_content(message))
    ]
    if len(image_indexes) <= keep_last:
        return list(messages)
    drop = set(image_indexes[:-keep_last] if keep_last else image_indexes)
    compacted: list[Any] = []
    for index, message in enumerate(messages):
        if index not in drop:
            compacted.append(message)
            continue
        placeholder = _image_placeholder_from_content(_message_content(message))
        compacted.append(_rewrite_message_content(message, placeholder=placeholder))
    return compacted


def is_vision_unsupported_error(exc: BaseException) -> bool:
    message = str(exc) or ""
    if _VISION_REJECT_RE.search(message):
        return True
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            body = response.json() if hasattr(response, "json") else {}
            if isinstance(body, Mapping):
                error = body.get("error")
                if isinstance(error, Mapping):
                    msg = str(error.get("message") or "")
                    if _VISION_REJECT_RE.search(msg):
                        return True
        except Exception:
            pass
    return False


__all__ = [
    "compact_message_images",
    "mark_runtime_vision_downgrade",
    "runtime_vision_downgraded",
    "MCP_MEDIA_ARTIFACT_KEY",
    "MCP_MEDIA_DESCRIPTOR_KEY",
    "attach_mcp_media_artifact",
    "build_mcp_call_content",
    "extract_mcp_transport_content_blocks",
    "is_vision_unsupported_error",
    "message_content_has_image_blocks",
    "minimal_probe_png_data_uri",
    "openai_multimodal_blocks",
    "png_image_block",
    "pop_mcp_media_from_artifacts",
    "sanitize_content_blocks_for_provider",
    "sanitize_messages_for_provider",
    "strip_image_blocks_from_messages",
]