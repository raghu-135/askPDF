from __future__ import annotations

import pytest
from langchain_openai import ChatOpenAI
from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

from langgraph_runtime.models.deep_research import (
    DeepResearchSubagentActionStructuredSchema,
    provider_subagent_action_openai_strict_json_schema,
    subagent_structured_action_to_decision,
)


def test_subagent_provider_strict_schema_uses_anyof_closed_objects():
    strict = provider_subagent_action_openai_strict_json_schema()
    assert "oneOf" not in strict
    assert len(strict["anyOf"]) == 3
    for variant in strict["anyOf"]:
        assert variant.get("type") == "object"
        assert variant.get("additionalProperties") is False
        required = variant.get("required")
        assert isinstance(required, list) and required
        props = variant.get("properties") or {}
        assert set(required) == set(props.keys())
    cursor_variant = next(
        variant
        for variant in strict["anyOf"]
        if set((variant.get("properties") or {}).keys()) == {"cursor"}
    )
    assert cursor_variant is not None


def test_subagent_schema_strict_payload_from_langchain_binding():
    llm = ChatOpenAI(model="gpt-4.1-mini", api_key="sk-test")
    llm.with_structured_output(
        DeepResearchSubagentActionStructuredSchema,
        method="json_schema",
    )
    strict = to_strict_json_schema(DeepResearchSubagentActionStructuredSchema)
    assert "oneOf" not in strict
    assert "anyOf" in strict
    assert len(strict["anyOf"]) == 3


def test_subagent_schema_rejects_finish_with_stray_cursor():
    with pytest.raises(ValidationError):
        DeepResearchSubagentActionStructuredSchema.model_validate(
            {"action": "finish", "cursor": "continuation-token"}
        )


def test_subagent_schema_read_context_cursor_extra_names_only_query():
    with pytest.raises(ValidationError) as caught:
        DeepResearchSubagentActionStructuredSchema.model_validate(
            {"action": "tool", "tool": "read_context", "cursor": "c", "query": "extra"}
        )
    message = str(caught.value)
    assert "query" in message
    assert "Remove extra field(s): query" in message


def test_subagent_schema_cursor_plus_source_id_names_source_only():
    with pytest.raises(ValidationError) as caught:
        DeepResearchSubagentActionStructuredSchema.model_validate(
            {"cursor": "continuation-token", "source_id": "src-1"}
        )
    message = str(caught.value)
    assert "source_id" in message


def test_subagent_structured_cursor_only_maps_to_read_context_tool():
    parsed = DeepResearchSubagentActionStructuredSchema.model_validate({"cursor": "tok"})
    decision = subagent_structured_action_to_decision(parsed)
    assert decision.action == "tool"
    assert decision.tool == "read_context"
    assert decision.cursor == "tok"