from __future__ import annotations

import json

import pytest
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from langgraph_runtime.models.deep_research import (
    DeepResearchSubagentActionStructuredSchema,
    subagent_structured_action_to_decision,
)


def _cursor_only_variant(schema: dict) -> dict | None:
    stack = [schema]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        props = node.get("properties")
        if (
            isinstance(props, dict)
            and set(props.keys()) == {"cursor"}
            and node.get("additionalProperties") is False
        ):
            return node
        for key in ("oneOf", "anyOf", "allOf", "$defs", "definitions"):
            nested = node.get(key)
            if isinstance(nested, dict):
                stack.extend(nested.values())
            elif isinstance(nested, list):
                stack.extend(item for item in nested if isinstance(item, dict))
    return None


def test_subagent_schema_binds_real_chat_openai_json_schema():
    llm = ChatOpenAI(model="gpt-4.1-mini", api_key="sk-test")
    llm.with_structured_output(
        DeepResearchSubagentActionStructuredSchema,
        method="json_schema",
    )
    provider_schema = DeepResearchSubagentActionStructuredSchema.model_json_schema()
    assert _cursor_only_variant(provider_schema) is not None


def test_subagent_schema_cursor_only_variant_additional_properties_false():
    schema = DeepResearchSubagentActionStructuredSchema.model_json_schema()
    cursor_variant = _cursor_only_variant(schema)
    assert cursor_variant is not None
    assert cursor_variant["additionalProperties"] is False


def test_subagent_schema_rejects_finish_with_stray_cursor():
    with pytest.raises(ValidationError):
        DeepResearchSubagentActionStructuredSchema.model_validate(
            {"action": "finish", "cursor": "continuation-token"}
        )


def test_subagent_schema_cursor_plus_extra_fields_names_extras_only():
    with pytest.raises(ValidationError) as caught:
        DeepResearchSubagentActionStructuredSchema.model_validate(
            {"cursor": "continuation-token", "source_id": "src-1"}
        )
    message = str(caught.value)
    assert "source_id" in message
    assert "action" not in message or "finish" not in message


def test_subagent_structured_cursor_only_maps_to_read_context_tool():
    parsed = DeepResearchSubagentActionStructuredSchema.model_validate({"cursor": "tok"})
    decision = subagent_structured_action_to_decision(parsed)
    assert decision.action == "tool"
    assert decision.tool == "read_context"
    assert decision.cursor == "tok"