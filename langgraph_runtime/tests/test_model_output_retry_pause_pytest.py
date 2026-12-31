import pytest

from langchain_core.messages import HumanMessage, ToolMessage
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_retry import is_tool_argument_validation_error, model_output_max_retries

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


def test_execution_value_error_is_not_tool_argument_validation():
    assert not is_tool_argument_validation_error(ValueError("execution failed"))


def test_subagent_tool_not_permitted_is_not_tool_argument_validation():
    assert not is_tool_argument_validation_error(
        AgentRuntimeError("subagent_tool_not_permitted", "forbidden tool")
    )