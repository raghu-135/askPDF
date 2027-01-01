from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from langgraph_runtime.workflows.model_output_loop import invoke_with_model_output_validation
from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from runtime_protocol.model_output_invalid import ModelOutputInvalid
from runtime_protocol.model_output_retry import MODEL_OUTPUT_RETRIES_EXHAUSTED, ModelOutputRetryBudget


@pytest.mark.asyncio
async def test_shared_budget_across_sequential_validation_loops(monkeypatch):
    monkeypatch.setenv("MODEL_OUTPUT_MAX_RETRIES", "1")
    budget = ModelOutputRetryBudget.fresh()
    selection_calls = {"n": 0}

    async def invoke(_messages):
        selection_calls["n"] += 1
        raise ModelOutputInvalid("invalid json")

    with pytest.raises(AgentRuntimeError):
        await invoke_with_model_output_validation(
            state={},
            config={"configurable": {}},
            node="deep_research_subagent",
            started=0.0,
            messages=[HumanMessage(content="pick")],
            invoke=invoke,
            parse=lambda _response: {},
            validate=lambda _parsed: [],
            model_name="test",
            shared_budget=budget,
        )
    assert len(budget.trace.attempts) == 2

    with pytest.raises(AgentRuntimeError) as error:
        await invoke_with_model_output_validation(
            state={},
            config={"configurable": {}},
            node="deep_research_subagent",
            started=0.0,
            messages=[HumanMessage(content="pick again")],
            invoke=invoke,
            parse=lambda _response: {},
            validate=lambda _parsed: [],
            model_name="test",
            shared_budget=budget,
        )
    assert error.value.code == MODEL_OUTPUT_RETRIES_EXHAUSTED
    assert len(budget.trace.attempts) >= 2


@pytest.mark.asyncio
async def test_shared_budget_allows_many_successful_validations(monkeypatch):
    monkeypatch.setenv("MODEL_OUTPUT_MAX_RETRIES", "2")
    budget = ModelOutputRetryBudget.fresh()
    calls = {"n": 0}

    async def invoke(_messages):
        calls["n"] += 1
        return {"content": "ok"}

    for _ in range(5):
        parsed, _response, _transport, trace = await invoke_with_model_output_validation(
            state={},
            config={"configurable": {}},
            node="deep_research_subagent",
            started=0.0,
            messages=[HumanMessage(content="act")],
            invoke=invoke,
            parse=lambda _response: {"ok": True},
            validate=lambda _parsed: [],
            model_name="test",
            shared_budget=budget,
        )
        assert parsed == {"ok": True}

    assert calls["n"] == 5
    assert budget.fixable_failure_count() == 0
    assert len(trace.attempts) == 0


@pytest.mark.asyncio
async def test_shared_budget_interleaves_successes_and_failures(monkeypatch):
    monkeypatch.setenv("MODEL_OUTPUT_MAX_RETRIES", "2")
    budget = ModelOutputRetryBudget.fresh()
    phase = {"n": 0}

    async def invoke(_messages):
        phase["n"] += 1
        if phase["n"] in {1, 3}:
            raise ModelOutputInvalid("bad")
        return {"content": "ok"}

    await invoke_with_model_output_validation(
        state={},
        config={"configurable": {}},
        node="deep_research_subagent",
        started=0.0,
        messages=[HumanMessage(content="first")],
        invoke=invoke,
        parse=lambda _response: {},
        validate=lambda _parsed: [],
        model_name="test",
        shared_budget=budget,
    )
    assert budget.fixable_failure_count() == 1

    await invoke_with_model_output_validation(
        state={},
        config={"configurable": {}},
        node="deep_research_subagent",
        started=0.0,
        messages=[HumanMessage(content="second")],
        invoke=invoke,
        parse=lambda _response: {},
        validate=lambda _parsed: [],
        model_name="test",
        shared_budget=budget,
    )
    assert budget.fixable_failure_count() == 2

    async def invoke_only_fail(_messages):
        raise ModelOutputInvalid("bad")

    with pytest.raises(AgentRuntimeError) as error:
        await invoke_with_model_output_validation(
            state={},
            config={"configurable": {}},
            node="deep_research_subagent",
            started=0.0,
            messages=[HumanMessage(content="exhaust")],
            invoke=invoke_only_fail,
            parse=lambda _response: {},
            validate=lambda _parsed: [],
            model_name="test",
            shared_budget=budget,
        )
    assert error.value.code == MODEL_OUTPUT_RETRIES_EXHAUSTED
    assert budget.fixable_failure_count() == 3
