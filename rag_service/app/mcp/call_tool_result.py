"""Build MCP SDK CallToolResult values from canonical ToolResult payloads."""

from __future__ import annotations

from typing import Any

from mcp import types

from app.agent.tool_contract import ToolResult
from runtime_protocol.mcp_media import build_mcp_call_content, pop_mcp_media_from_artifacts


def call_tool_result_from_tool_result(result: ToolResult) -> types.CallToolResult:
    artifacts, images = pop_mcp_media_from_artifacts(result.artifacts)
    canonical = result.model_copy(update={"artifacts": artifacts})
    structured = canonical.to_payload()
    text = str(structured.get("content") or "")
    content_blocks = build_mcp_call_content(text, images)
    sdk_blocks: list[types.TextContent | types.ImageContent] = []
    for block in content_blocks:
        if block.get("type") == "text":
            sdk_blocks.append(types.TextContent(type="text", text=str(block.get("text") or "")))
        elif block.get("type") == "image":
            sdk_blocks.append(
                types.ImageContent(
                    type="image",
                    data=str(block.get("data") or ""),
                    mimeType=str(block.get("mimeType") or "image/png"),
                )
            )
    if not sdk_blocks:
        sdk_blocks = [types.TextContent(type="text", text=text)]
    return types.CallToolResult(
        content=sdk_blocks,
        structuredContent=structured,
        isError=not result.ok or result.error is not None,
    )


def call_tool_result_from_mapping(payload: dict[str, Any]) -> types.CallToolResult:
    result = ToolResult.model_validate(payload)
    return call_tool_result_from_tool_result(result)


__all__ = ["call_tool_result_from_tool_result", "call_tool_result_from_mapping"]