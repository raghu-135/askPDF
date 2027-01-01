import json
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_runtime_mcp_wrapper_preserves_search_arguments(monkeypatch):
    from langgraph_runtime import mcp_client

    calls = []

    async def fake_call(name, arguments, config):
        calls.append((name, arguments, config))
        return json.dumps({"ok": True, "content": "ok", "sources": [], "artifacts": {}, "warnings": [], "error": None, "metrics": {}, "trace": {}})

    monkeypatch.setattr(mcp_client, "_call", fake_call)
    tool = mcp_client.create_mcp_langchain_tool("search_knowledge")
    await tool.ainvoke(
        {"query": "external runtime boundary", "max_results": 7},
        config={"configurable": {"mcp_execution_context_token": "grant"}},
    )

    assert calls[0][0] == "search_knowledge"
    assert calls[0][1]["query"] == "external runtime boundary"
    assert calls[0][1]["max_results"] == 7
    assert calls[0][1]["level"] == "chunk"


def _result(**overrides):
    payload = {
        "ok": True,
        "content": "evidence",
        "sources": [],
        "artifacts": {},
        "warnings": [],
        "error": None,
        "metrics": {},
        "trace": {},
    }
    payload.update(overrides)
    return SimpleNamespace(structuredContent=payload, isError=False, content=[])


def test_runtime_mcp_decoder_rejects_missing_or_contradictory_envelopes():
    from langgraph_runtime.mcp_client import _decode_result

    with pytest.raises(ValueError):
        _decode_result("search_documents", SimpleNamespace(structuredContent=None, isError=False), "")
    with pytest.raises(ValueError):
        _decode_result("search_documents", _result(ok=False), "")
    with pytest.raises(ValueError):
        _decode_result("search_documents", _result(ok=True, sources={}), "")


def test_runtime_mcp_decoder_preserves_valid_success_and_failure_envelopes():
    from langgraph_runtime.mcp_client import _decode_result

    assert _decode_result("search_documents", _result(), "")["content"] == "evidence"
    failure = _result(ok=False, error={"code": "tool_failed", "message": "no access"})
    failure.isError = True
    assert _decode_result("search_documents", failure, "")["ok"] is False


def test_runtime_mcp_wrapper_advertises_required_query_schema():
    from langgraph_runtime.mcp_client import _argument_model, create_mcp_langchain_tool

    schema = _argument_model("search_web").model_json_schema()
    assert schema["required"] == ["query"]
    assert create_mcp_langchain_tool("search_web").args_schema.__name__ == "_LangChainPermissiveToolArguments"
