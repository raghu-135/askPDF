import copy
import json

import pytest
from jsonschema import Draft202012Validator

from app.agent.tool_registry import TOOL_FRIENDLY_CONFIG
from app.mcp.registry import MCP_TOOL_DEFINITIONS, descriptor, validate_registry
from app.services.document_pipeline import stable_source_id
from app.tools.contracts import ReadContextToolArguments
def test_mcp_registry_matches_authoritative_tool_registry():
    validate_registry()
    for name, (model, _) in MCP_TOOL_DEFINITIONS.items():
        item = descriptor(name, model)
        assert item["name"] == TOOL_FRIENDLY_CONFIG[name]["mcp_tool"]
        assert item["_meta"]["com.askpdf/contract-id"] == TOOL_FRIENDLY_CONFIG[name]["id"]
        assert "inputSchema" in item
        assert item["outputSchema"]["required"] == ["ok", "content", "sources", "artifacts", "warnings", "error", "metrics", "trace"]


def test_document_source_ids_round_trip_through_context_contract():
    source_id = stable_source_id("file-hash", "generation", "chunk")
    request = ReadContextToolArguments(source_id=source_id, token_budget=2000)
    assert request.source_id == source_id
    assert request.token_budget == 2000


def test_research_canvas_input_schema_has_no_refs_or_defs():
    validate_registry()
    schema = descriptor("research_canvas", MCP_TOOL_DEFINITIONS["research_canvas"])["inputSchema"]
    encoded = json.dumps(schema)
    assert "$defs" not in encoded
    assert "$ref" not in encoded


def test_research_canvas_input_schema_requires_create_fields():
    validate_registry()
    schema = descriptor("research_canvas", MCP_TOOL_DEFINITIONS["research_canvas"])["inputSchema"]
    validator = Draft202012Validator(schema)
    validator.validate(
        {
            "operation": "create",
            "title": "Report",
            "source": "# Hi\n\nBody with cite <Cite id=\"src_a\"/>",
            "allowed_cite_ids": ["src_a"],
        }
    )
    validator.validate({"operation": "view", "canvas_id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"})
