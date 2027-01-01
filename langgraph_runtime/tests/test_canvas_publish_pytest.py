import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from pydantic import ValidationError

from langgraph_runtime.mcp_client import _ResearchCanvasArguments, create_mcp_langchain_tool
_CANVAS_SYNTHESIS_STATE = {
    "question": "Compare these papers in an evidence matrix canvas",
}

from langgraph_runtime.workflows.canvas_publish import (
    resolve_supersedes_id_from_state,
    apply_canvas_publish_identity,
    CanvasDraftNormalizeError,
    canvas_idempotency_key,
    prepare_research_canvas_create_input,
    sanitize_supersedes_id_for_publish,
    synthesize_with_canvas_publish,
)
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_retry import MODEL_OUTPUT_RETRIES_EXHAUSTED


def test_research_canvas_schema_exposes_operation():
    schema = _ResearchCanvasArguments.model_json_schema()
    props = schema.get("properties", {})
    assert "operation" in props
    assert "source" in props
    assert "layout" not in props


@pytest.mark.asyncio
async def test_research_canvas_rejects_query_only_arguments():
    from langgraph_runtime.mcp_client import coerce_tool_arguments

    with pytest.raises(AgentRuntimeError) as exc:
        coerce_tool_arguments("research_canvas", {"query": "make a canvas"})
    assert exc.value.code == "tool_arguments_invalid"


def test_canvas_idempotency_key_distinguishes_create_and_revision():
    state = {"agent_run_id": "run-42"}
    assert canvas_idempotency_key(state) == "research_canvas:run-42:create"
    assert canvas_idempotency_key(state, supersedes_id="canvas-1") == "research_canvas:run-42:canvas-1"


def test_prepare_research_canvas_input_requires_source():
    with pytest.raises(CanvasDraftNormalizeError):
        prepare_research_canvas_create_input({"title": "X"})


def test_prepare_research_canvas_input_accepts_create():
    payload = prepare_research_canvas_create_input({
        "operation": "create",
        "title": "Events",
        "source": "# Events\n\nTimeline content with enough length for validation. <Cite id=\"src_a\"/>",
    })
    assert payload["operation"] == "create"
    assert "source" in payload


def test_research_canvas_arguments_accept_create():
    args = _ResearchCanvasArguments(
        operation="create",
        title="Resume Skills Matrix",
        source="# Skills\n\nContent.",
    )
    assert args.title == "Resume Skills Matrix"


@pytest.mark.asyncio
async def test_helper_skips_mcp_when_spec_normalizes_to_empty_sections(monkeypatch):
    tool_calls = []

    async def fake_llm(func, messages, **_kwargs):
        return await func(messages)

    async def fake_tool(name, tool_input, **_kwargs):
        tool_calls.append((name, tool_input))
        return {"ok": True, "content": "ok", "error": None, "trace": {"tool_name": name}}

    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_llm_for_node", fake_llm)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_tool_for_node", fake_tool)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.append_tool_event_for_node", lambda *args, **kwargs: [])
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.tool_config_for_node", lambda *args, **kwargs: {"configurable": {"tool_call_id": "call-1"}})
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.normalize_tool_result", lambda raw, **kwargs: raw)

    class Bound:
        async def ainvoke(self, messages):
            if any(isinstance(item, ToolMessage) for item in messages):
                return SimpleNamespace(content="Prose only.", tool_calls=[], usage_metadata={})
            return SimpleNamespace(
                content="",
                tool_calls=[{
                    "name": "research_canvas",
                    "id": "call-1",
                    "args": {"operation": "create", "title": "X"},
                }],
                usage_metadata={},
            )

    class LLM:
        def bind_tools(self, _tools):
            return Bound()

        async def ainvoke(self, _messages):
            return SimpleNamespace(content="Prose only.", tool_calls=[], usage_metadata={})

    with pytest.raises(AgentRuntimeError) as raised:
        await synthesize_with_canvas_publish(
            LLM(),
            [HumanMessage(content="Compare")],
            state={
                "allowed_tool_ids": ["research_canvas_publish"],
                "agent_run_id": "run-1",
                "llm_model": "test",
                **_CANVAS_SYNTHESIS_STATE,
            },
            config={},
            node="synthesizer",
            started=0.0,
        )
    assert raised.value.code == MODEL_OUTPUT_RETRIES_EXHAUSTED
    assert tool_calls == []


@pytest.mark.asyncio
async def test_helper_does_not_invoke_publish_when_not_admitted(monkeypatch):
    async def fake_llm(func, messages, **_kwargs):
        return await func(messages)

    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_llm_for_node", fake_llm)
    monkeypatch.setattr(
        "langgraph_runtime.workflows.canvas_publish.invoke_tool_for_node",
        AsyncMock(side_effect=AssertionError("research_canvas must not run")),
    )

    class LLM:
        def bind_tools(self, _tools):
            raise AssertionError("tools must not bind when canvas emit is not admitted")

        async def ainvoke(self, _messages):
            return SimpleNamespace(content="Prose answer", tool_calls=[], usage_metadata={})

    result = await synthesize_with_canvas_publish(
        LLM(),
        [HumanMessage(content="Summarize")],
        state={"allowed_tool_ids": ["document_search_knowledge"], "llm_model": "test"},
        config={},
        node="synthesizer",
        started=0.0,
    )
    assert result["published"] is False
    assert result["answer"] == "Prose answer"


@pytest.mark.asyncio
async def test_helper_invokes_research_canvas_once_with_draft(monkeypatch):
    tool_calls = []

    async def fake_llm(func, messages, **_kwargs):
        return await func(messages)

    async def fake_tool(name, tool_input, **_kwargs):
        tool_calls.append((name, tool_input))
        return {"ok": True, "content": "published Advisor Models", "error": None, "trace": {"tool_name": name}}

    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_llm_for_node", fake_llm)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_tool_for_node", fake_tool)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.append_tool_event_for_node", lambda *args, **kwargs: [])
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.tool_config_for_node", lambda *args, **kwargs: {})
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.normalize_tool_result", lambda raw, **kwargs: raw)

    draft = {
        "operation": "create",
        "title": "Advisor Models",
        "source": (
            "# Advisor Models\n\n"
            "Claim one with enough characters for validation. <Cite id=\"src_web\"/>"
        ),
        "allowed_cite_ids": ["src_web"],
    }

    class Bound:
        async def ainvoke(self, messages):
            if any(isinstance(item, ToolMessage) for item in messages):
                raise AssertionError("bound model should unbind after a successful publish")
            return SimpleNamespace(
                content="",
                tool_calls=[{"name": "research_canvas", "id": "call-1", "args": draft}],
                usage_metadata={},
            )

    class LLM:
        def bind_tools(self, _tools):
            return Bound()

        async def ainvoke(self, _messages):
            return SimpleNamespace(content="See the canvas Advisor Models.", tool_calls=[], usage_metadata={})

    result = await synthesize_with_canvas_publish(
        LLM(),
        [HumanMessage(content="Compare")],
        state={
            "allowed_tool_ids": ["research_canvas_publish"],
            "agent_run_id": "run-1",
            "llm_model": "test",
            **_CANVAS_SYNTHESIS_STATE,
        },
        config={},
        node="synthesizer",
        started=0.0,
    )
    assert result["published"] is True
    assert result["answer"] == ""
    assert tool_calls == [
        (
            "research_canvas",
            {
                **draft,
                "idempotency_key": "research_canvas:run-1:create",
            },
        )
    ]


@pytest.mark.asyncio
async def test_helper_rejects_legacy_block_shaped_args(monkeypatch):
    tool_calls = []

    async def fake_llm(func, messages, **_kwargs):
        return await func(messages)

    async def fake_tool(name, tool_input, **_kwargs):
        tool_calls.append((name, tool_input))
        return {"ok": True, "content": "published", "error": None, "trace": {"tool_name": name}}

    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_llm_for_node", fake_llm)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_tool_for_node", fake_tool)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.append_tool_event_for_node", lambda *args, **kwargs: [])
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.tool_config_for_node", lambda *args, **kwargs: {})
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.normalize_tool_result", lambda raw, **kwargs: raw)

    class Bound:
        async def ainvoke(self, messages):
            if any(isinstance(item, ToolMessage) for item in messages):
                return SimpleNamespace(content="See the canvas.", tool_calls=[], usage_metadata={})
            return SimpleNamespace(
                content="",
                tool_calls=[{"name": "research_canvas", "id": "call-1", "args": {"type": "markdown", "content": "A claim"}}],
                usage_metadata={},
            )

    class LLM:
        def bind_tools(self, _tools):
            return Bound()

        async def ainvoke(self, _messages):
            return SimpleNamespace(content="See the canvas.", tool_calls=[], usage_metadata={})

    result = await synthesize_with_canvas_publish(
        LLM(),
        [HumanMessage(content="Compare")],
        state={"allowed_tool_ids": ["research_canvas_publish"], "agent_run_id": "run-1", "llm_model": "test"},
        config={},
        node="deep_task_synthesizer",
        started=0.0,
    )
    assert result["published"] is False
    assert tool_calls == []


@pytest.mark.asyncio
async def test_helper_keeps_prose_after_admission_failure(monkeypatch):
    async def fake_llm(func, messages, **_kwargs):
        return await func(messages)

    async def fake_tool(_name, _tool_input, **_kwargs):
        return {"ok": False, "content": "missing citations", "error": {"code": "research_canvas_missing_citations"}, "trace": {}}

    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_llm_for_node", fake_llm)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_tool_for_node", fake_tool)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.append_tool_event_for_node", lambda *args, **kwargs: [])
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.tool_config_for_node", lambda *args, **kwargs: {})
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.normalize_tool_result", lambda raw, **kwargs: raw)

    class Bound:
        async def ainvoke(self, messages):
            if any(isinstance(item, ToolMessage) for item in messages):
                return SimpleNamespace(
                    content='Fallback.\n\nresearch_canvas(title="X")\n',
                    tool_calls=[],
                    usage_metadata={},
                )
            return SimpleNamespace(
                content="",
                tool_calls=[{
                    "name": "research_canvas",
                    "id": "call-1",
                    "args": {
                        "operation": "create",
                        "title": "X",
                        "source": "# X\n\nClaim with validation length padding. <Cite id=\"src_x\"/>",
                        "allowed_cite_ids": ["src_x"],
                    },
                }],
                usage_metadata={},
            )

    class LLM:
        def bind_tools(self, _tools):
            return Bound()

        async def ainvoke(self, _messages):
            raise AssertionError("unbound model must not run while emit is admitted")

    with pytest.raises(AgentRuntimeError) as raised:
        await synthesize_with_canvas_publish(
            LLM(),
            [HumanMessage(content="Compare")],
            state={
                "allowed_tool_ids": ["research_canvas_publish"],
                "agent_run_id": "run-1",
                "llm_model": "test",
                **_CANVAS_SYNTHESIS_STATE,
            },
            config={},
            node="deep_task_synthesizer",
            started=0.0,
        )
    assert raised.value.code == MODEL_OUTPUT_RETRIES_EXHAUSTED


@pytest.mark.asyncio
async def test_failed_publish_exhausts_model_output_retries_without_prose_recovery(monkeypatch):
    unbound_calls = 0

    async def fake_llm(func, messages, **_kwargs):
        return await func(messages)

    async def fake_tool(_name, _tool_input, **_kwargs):
        return {"ok": False, "content": "invalid spec", "error": {"code": "research_canvas_invalid_spec"}, "trace": {}}

    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_llm_for_node", fake_llm)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_tool_for_node", fake_tool)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.append_tool_event_for_node", lambda *args, **kwargs: [])
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.tool_config_for_node", lambda *args, **kwargs: {})
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.normalize_tool_result", lambda raw, **kwargs: raw)

    class Bound:
        async def ainvoke(self, _messages):
            return SimpleNamespace(
                content="",
                tool_calls=[{
                    "name": "research_canvas",
                    "id": "call-1",
                    "args": {
                        "operation": "create",
                        "title": "X",
                        "source": "# X\n\nClaim with validation length padding. <Cite id=\"src_x\"/>",
                        "allowed_cite_ids": ["src_x"],
                    },
                }],
                usage_metadata={},
            )

    class LLM:
        def bind_tools(self, _tools):
            return Bound()

        async def ainvoke(self, _messages):
            nonlocal unbound_calls
            unbound_calls += 1
            return SimpleNamespace(content="Factual answer from recovery.", tool_calls=[], usage_metadata={})

    with pytest.raises(AgentRuntimeError) as raised:
        await synthesize_with_canvas_publish(
            LLM(),
            [HumanMessage(content="What year was BERT published?")],
            state={
                "allowed_tool_ids": ["research_canvas_publish"],
                "agent_run_id": "run-1",
                "llm_model": "test",
                "question": "Build a timeline canvas about BERT publication history",
                **_CANVAS_SYNTHESIS_STATE,
            },
            config={},
            node="synthesizer",
            started=0.0,
        )
    assert raised.value.code == MODEL_OUTPUT_RETRIES_EXHAUSTED
    assert unbound_calls == 0


@pytest.mark.asyncio
async def test_canvas_publish_re_raises_tool_transport_errors(monkeypatch):
    async def fake_llm(func, messages, **_kwargs):
        return await func(messages)

    async def fake_tool(*_args, **_kwargs):
        raise ConnectionError("mcp transport down")

    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_llm_for_node", fake_llm)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_tool_for_node", fake_tool)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.append_tool_event_for_node", lambda *args, **kwargs: [])
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.tool_config_for_node", lambda *args, **kwargs: {})
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.normalize_tool_result", lambda raw, **kwargs: raw)

    draft = {
        "operation": "create",
        "title": "Advisor Models",
        "source": "# Advisor Models\n\nClaim one with enough characters for validation. <Cite id=\"src_web\"/>",
        "allowed_cite_ids": ["src_web"],
    }

    class Bound:
        async def ainvoke(self, _messages):
            return SimpleNamespace(
                content="",
                tool_calls=[{"name": "research_canvas", "id": "call-1", "args": draft}],
                usage_metadata={},
            )

    class LLM:
        def bind_tools(self, _tools):
            return Bound()

    with pytest.raises(ConnectionError, match="mcp transport"):
        await synthesize_with_canvas_publish(
            LLM(),
            [HumanMessage(content="Compare")],
            state={
                "allowed_tool_ids": ["research_canvas_publish"],
                "agent_run_id": "run-1",
                "llm_model": "test",
                **_CANVAS_SYNTHESIS_STATE,
            },
            config={},
            node="synthesizer",
            started=0.0,
        )


@pytest.mark.asyncio
async def test_canvas_publish_infra_tool_error_code_fails_without_model_retry(monkeypatch):
    async def fake_llm(func, messages, **_kwargs):
        return await func(messages)

    async def fake_tool(*_args, **_kwargs):
        return {
            "ok": False,
            "content": "service unavailable",
            "error": {"code": "mcp_unavailable", "message": "MCP host unreachable"},
            "trace": {},
        }

    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_llm_for_node", fake_llm)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.invoke_tool_for_node", fake_tool)
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.append_tool_event_for_node", lambda *args, **kwargs: [])
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.tool_config_for_node", lambda *args, **kwargs: {})
    monkeypatch.setattr("langgraph_runtime.workflows.canvas_publish.normalize_tool_result", lambda raw, **kwargs: raw)

    draft = {
        "operation": "create",
        "title": "Advisor Models",
        "source": "# Advisor Models\n\nClaim one with enough characters for validation. <Cite id=\"src_web\"/>",
        "allowed_cite_ids": ["src_web"],
    }

    class Bound:
        async def ainvoke(self, _messages):
            return SimpleNamespace(
                content="",
                tool_calls=[{"name": "research_canvas", "id": "call-1", "args": draft}],
                usage_metadata={},
            )

    class LLM:
        def bind_tools(self, _tools):
            return Bound()

    with pytest.raises(AgentRuntimeError) as raised:
        await synthesize_with_canvas_publish(
            LLM(),
            [HumanMessage(content="Compare")],
            state={
                "allowed_tool_ids": ["research_canvas_publish"],
                "agent_run_id": "run-1",
                "llm_model": "test",
                **_CANVAS_SYNTHESIS_STATE,
            },
            config={},
            node="synthesizer",
            started=0.0,
        )
    assert raised.value.code == "mcp_unavailable"


def test_resolve_supersedes_id_from_state_reads_quoted_canvas():
    canvas_id = "41a7cdc2-1234-5678-9abc-def012345678"
    state = {"question": f"Please update {canvas_id} with a stronger summary."}
    assert resolve_supersedes_id_from_state(state, None) == canvas_id
    explicit = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    assert resolve_supersedes_id_from_state(state, explicit) == explicit


def test_apply_canvas_publish_identity_keeps_explicit_supersedes_and_idempotency_key():
    canvas_id = "41a7cdc2-1234-5678-9abc-def012345678"
    state = {"agent_run_id": "run-42", "question": "Revise the canvas"}
    payload = apply_canvas_publish_identity(
        {"operation": "create", "title": "Updated", "source": "# Body"},
        state,
        canvas_id,
    )
    assert payload["supersedes_id"] == canvas_id
    assert payload["idempotency_key"] == f"research_canvas:run-42:{canvas_id}"


def test_sanitize_supersedes_id_drops_file_hash_and_garbage():
    file_hash = "3deaaae75be4cddfd0b34d7568ae5635"
    assert sanitize_supersedes_id_for_publish(file_hash) is None
    assert sanitize_supersedes_id_for_publish("Resume Skills Matrix") is None
    canvas_id = "41a7cdc2-1234-5678-9abc-def012345678"
    assert sanitize_supersedes_id_for_publish(canvas_id) == canvas_id


