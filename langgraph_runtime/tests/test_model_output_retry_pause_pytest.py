import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from langchain_core.messages import HumanMessage, ToolMessage
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_retry import (
    MODEL_OUTPUT_RETRIES_EXHAUSTED,
    is_tool_argument_validation_error,
    model_output_max_retries,
    step_failure_from_model_output_error,
)

from langgraph_runtime.workflows import deep_research_nodes
from langgraph_runtime.workflows.deep_research_execution import RuntimeExecutionServices
from langgraph_runtime.workflows.model_output_loop import invoke_with_model_output_validation


@pytest.mark.asyncio
async def test_model_output_validation_retries_then_raises():
    calls = {"count": 0}

    async def invoke(_messages):
        calls["count"] += 1
        return {"content": '{"bad": true}'}

    def parse(response):
        import json

        payload = json.loads(response["content"])
        return payload

    def validate(_parsed):
        return ["route is required"]

    with pytest.raises(AgentRuntimeError) as error:
        await invoke_with_model_output_validation(
            state={},
            config={"configurable": {}},
            node="test-node",
            started=0.0,
            messages=[HumanMessage(content="test")],
            invoke=invoke,
            parse=parse,
            validate=validate,
            model_name="test-model",
            max_retries=2,
        )
    assert error.value.code == "model_output_retries_exhausted"
    assert calls["count"] == 3


def test_manual_step_failure_retry_resets_dispatch_attempt_without_max_attempts_check():
    state = {
        "task_todos": [
            {"id": "todo-fail", "status": "failed", "attempt": 2, "max_attempts": 2, "version": 1, "dependency_ids": []},
            {"id": "todo-child", "status": "blocked", "result_summary": "dependency_failed:todo-fail", "dependency_ids": ["todo-fail"]},
        ],
        "task_step_failure_retry": {"todo_id": "todo-fail"},
        "task_limits": {"max_attempts": 2},
    }
    services = RuntimeExecutionServices(
        todos=None,
        artifacts=None,
        budgets=None,
        cancellation=type("C", (), {"requested": lambda self: False})(),
        events=None,
        memory=None,
        state=state,
    )
    meta = services.apply_step_failure_retry()
    assert meta["attempt"] == 1
    assert state["task_todos"][0]["status"] == "pending"
    assert state["task_todos"][1]["status"] == "pending"


def test_apply_step_failure_retry_does_not_unblock_substring_todo_id():
    state = {
        "task_todos": [
            {"id": "t1", "status": "failed", "attempt": 2, "max_attempts": 2, "version": 1, "dependency_ids": []},
            {
                "id": "t10",
                "status": "blocked",
                "result_summary": "dependency_failed:t10",
                "dependency_ids": ["t10"],
                "version": 1,
            },
        ],
        "task_step_failure_retry": {"todo_id": "t1"},
        "task_limits": {"max_attempts": 2},
    }
    services = RuntimeExecutionServices(
        todos=None,
        artifacts=None,
        budgets=None,
        cancellation=type("C", (), {"requested": lambda self: False})(),
        events=None,
        memory=None,
        state=state,
    )
    services.apply_step_failure_retry()
    assert state["task_todos"][0]["status"] == "pending"
    assert state["task_todos"][1]["status"] == "blocked"


def test_execution_value_error_is_not_tool_argument_validation():
    assert not is_tool_argument_validation_error(ValueError("execution failed"))


def test_subagent_tool_not_permitted_is_not_tool_argument_validation():
    assert not is_tool_argument_validation_error(
        AgentRuntimeError("subagent_tool_not_permitted", "forbidden tool")
    )


def test_step_failure_from_model_output_error_preserves_retry_trace():
    trace = {"attempts": [{"attempt": 1, "validation_errors": ["pass must be boolean"]}]}
    exc = AgentRuntimeError(
        MODEL_OUTPUT_RETRIES_EXHAUSTED,
        "Model output retries exhausted",
        details={"model_output_retry": trace},
    )
    payload = step_failure_from_model_output_error(exc, step_id="evidence_critic")
    assert payload["task_controller_route"] == "pause"
    assert payload["task_step_failure"]["step_kind"] == "model_step"
    assert payload["task_step_failure"]["error_code"] == MODEL_OUTPUT_RETRIES_EXHAUSTED
    assert "todo_id" not in payload["task_step_failure"]
    assert payload["task_step_failure"]["attempts"] == trace["attempts"]


@pytest.mark.asyncio
async def test_evidence_critic_pauses_when_model_output_retries_exhausted(monkeypatch):
    exc = AgentRuntimeError(
        MODEL_OUTPUT_RETRIES_EXHAUSTED,
        "critic failed validation",
        details={"model_output_retry": {"attempts": [{"attempt": 3, "validation_errors": ["pass must be an explicit boolean"]}]}},
    )
    monkeypatch.setattr(
        deep_research_nodes,
        "invoke_with_model_output_validation",
        AsyncMock(side_effect=exc),
    )
    state = {
        "final_answer": "Report body",
        "question": "Q",
        "task_evidence_manifest": [],
        "task_incomplete_reasons": [],
        "task_course_corrections": [],
        "task_todos": [],
    }
    result = await deep_research_nodes.evidence_critic(state, {"configurable": {}})
    assert result["task_controller_route"] == "pause"
    assert result["task_step_failure"]["step_id"] == deep_research_nodes.DEEP_NODE_CRITIC


@pytest.mark.asyncio
async def test_deep_task_planner_pauses_when_model_output_retries_exhausted(monkeypatch):
    exc = AgentRuntimeError(
        MODEL_OUTPUT_RETRIES_EXHAUSTED,
        "planner failed validation",
        details={"model_output_retry": {"attempts": [{"attempt": 2, "validation_errors": ["invalid plan"]}]}},
    )
    monkeypatch.setattr(
        deep_research_nodes,
        "invoke_with_model_output_validation",
        AsyncMock(side_effect=exc),
    )
    monkeypatch.setattr(deep_research_nodes, "_emit_planner_validation", AsyncMock(return_value=None))
    services = SimpleNamespace(
        pending_course_corrections=AsyncMock(return_value=[]),
        resolve_memory=AsyncMock(return_value={"memories": [], "excluded_memory_ids": []}),
    )
    monkeypatch.setattr(deep_research_nodes, "services_from_config", lambda *_a, **_k: services)
    state = {
        "agent_task_id": "task-1",
        "question": "Plan research",
        "web_search_mode": "off",
        "browser_access_mode": "off",
        "task_enabled_profiles": ["document_researcher"],
        "task_limits": {"max_todos": 5},
        "task_todos": [],
        "context_window": 128_000,
    }
    result = await deep_research_nodes.deep_task_planner(state, {"configurable": {}})
    assert result["task_controller_route"] == "pause"
    assert result["task_step_failure"]["step_id"] == deep_research_nodes.DEEP_NODE_PLANNER


@pytest.mark.asyncio
async def test_deep_task_synthesizer_pauses_when_model_output_retries_exhausted(monkeypatch):
    exc = AgentRuntimeError(
        MODEL_OUTPUT_RETRIES_EXHAUSTED,
        "synthesis failed validation",
        details={"model_output_retry": {"attempts": [{"attempt": 2, "validation_errors": ["synthesis answer must be non-empty"]}]}},
    )
    monkeypatch.setattr(
        deep_research_nodes,
        "invoke_with_model_output_validation",
        AsyncMock(side_effect=exc),
    )
    services = SimpleNamespace(
        report_contents=AsyncMock(return_value=([], [])),
        events=None,
    )
    monkeypatch.setattr(deep_research_nodes, "services_from_config", lambda *_a, **_k: services)
    monkeypatch.setattr(deep_research_nodes, "assemble_artifact_context", AsyncMock(return_value={}))
    state = {
        "agent_task_id": "task-1",
        "question": "Summarize",
        "task_todos": [{"id": "todo-1", "status": "completed", "required": True}],
        "task_evidence_manifest": [],
        "task_limits": {},
        "allowed_tool_ids": [],
        "context_window": 128_000,
    }
    result = await deep_research_nodes.deep_task_synthesizer(state, {"configurable": {}})
    assert result["task_controller_route"] == "pause"
    assert result["task_step_failure"]["step_id"] == deep_research_nodes.DEEP_NODE_SYNTHESIZER
