from app.agent.tool_registry import (
    TOOL_CONTRACT_METADATA,
    TOOL_FRIENDLY_CONFIG,
    get_tool_contract_metadata,
    known_tool_contract_ids,
    list_tool_contract_metadata,
    validate_tool_call_allowed,
)
from app.product_orchestration.builtin_workflows import load_builtin_workflows


def _builtin_spec(builtin_key: str):
    for workflow in load_builtin_workflows():
        if workflow.get("builtin_key") == builtin_key:
            return workflow["spec_json"]
    raise AssertionError(f"Missing builtin workflow fixture: {builtin_key}")


def test_search_and_read_context_prompts_expand_omitted_sources():
    search = TOOL_FRIENDLY_CONFIG["search_knowledge"]["default_prompt"]
    read = TOOL_FRIENDLY_CONFIG["read_context"]["default_prompt"]
    assert "tool_response_truncated" in search
    assert "read_context" in search
    assert "omitted" in search
    assert "Do not repeat a similar search_knowledge" in search
    assert "source_id" in read
    assert "pages" in read
    assert "section|table" in read
    assert "do not pass both" in read.lower()


def test_tool_contract_metadata_covers_user_facing_tool_ids():
    friendly_ids = {
        config["id"]
        for config in TOOL_FRIENDLY_CONFIG.values()
        if isinstance(config, dict) and config.get("id")
    }

    assert friendly_ids <= known_tool_contract_ids()


def test_router_rag_allowed_tool_ids_are_contract_ids():
    allowed_tool_ids = set(_builtin_spec("router_rag_agent")["config"]["allowed_tool_ids"])

    assert allowed_tool_ids <= known_tool_contract_ids()


def test_chat_builtin_workflows_admit_research_canvas_publish():
    builtin_keys = (
        "router_rag_agent",
        "plan_execute_rag_agent",
        "evaluator_replanner_rag_agent",
        "orchestrator_worker_rag_agent",
    )
    for builtin_key in builtin_keys:
        allowed = _builtin_spec(builtin_key)["config"]["allowed_tool_ids"]
        assert "research_canvas_publish" in allowed


def test_tool_contract_metadata_exposes_graph_integration_fields():
    document_contract = get_tool_contract_metadata("search_knowledge")
    memory_contract = get_tool_contract_metadata("search_durable_memory")
    web_contract = get_tool_contract_metadata("search_web")
    records = list_tool_contract_metadata()

    assert document_contract["id"] == "document_search_knowledge"
    assert document_contract["category"] == "retrieval"
    assert document_contract["allowed_caller_nodes"] == ["retrieval_worker", "deep_research_subagent", "context_loader"]
    assert document_contract["artifact_keys"] == ["matches", "readiness", "continuation"]
    assert "missing_thread_context" in document_contract["warning_codes"]

    assert memory_contract["id"] == "durable_memory"
    assert memory_contract["allowed_caller_nodes"] == [
        "durable_memory_worker",
        "deep_research_subagent",
        "context_loader",
    ]
    assert memory_contract["artifact_keys"] == [
        "memory_refs",
        "memory_scopes",
        "memory_scope_policy",
    ]
    assert "no_relevant_memory" in memory_contract["warning_codes"]

    assert web_contract["id"] == "live_web_recon"
    assert web_contract["allowed_caller_nodes"] == [
        "web_worker",
        "deep_research_subagent",
        "context_loader",
    ]
    assert "web_search_disabled" in web_contract["warning_codes"]

    assert any(record["tool_name"] == "search_knowledge" and record["display_name"] == "Search Knowledge" for record in records)
    assert records == sorted(records, key=lambda record: record["tool_name"])


def test_tool_contract_records_are_schema_like():
    for tool_name, contract in TOOL_CONTRACT_METADATA.items():
        assert contract["id"]
        assert contract["category"]
        assert isinstance(contract["allowed_caller_nodes"], list)
        assert isinstance(contract["artifact_keys"], list)
        assert isinstance(contract["warning_codes"], list)
        metadata = get_tool_contract_metadata(tool_name)
        assert metadata["tool_name"] == tool_name
        assert metadata["id"] == contract["id"]
        assert metadata["category"] == contract["category"]
        assert metadata["allowed_caller_nodes"] == contract["allowed_caller_nodes"]
        assert metadata["artifact_keys"] == contract["artifact_keys"]
        assert metadata["warning_codes"] == contract["warning_codes"]


def test_tool_call_validation_enforces_allowed_caller_nodes():
    validate_tool_call_allowed("search_knowledge", "context_loader")
    validate_tool_call_allowed("search_knowledge", "retrieval_worker")
    validate_tool_call_allowed("search_thread_conversation_history", "thread_conversation_history_worker")
    validate_tool_call_allowed("search_durable_memory", "durable_memory_worker")
    validate_tool_call_allowed("search_durable_memory", "context_loader")
    validate_tool_call_allowed("search_thread_events", "thread_events_worker")
    validate_tool_call_allowed("search_web", "web_worker")
    validate_tool_call_allowed("search_web", "context_loader")
    validate_tool_call_allowed("search_knowledge", "deep_research_subagent")
    validate_tool_call_allowed("view_pdf_page", "deep_research_subagent")
    validate_tool_call_allowed("view_pdf_page", "retrieval_worker")
    validate_tool_call_allowed("inspect_document", "synthesizer")
    validate_tool_call_allowed("inspect_document", "deep_task_synthesizer")
    validate_tool_call_allowed("view_pdf_page", "finalizer")
    validate_tool_call_allowed("research_canvas", "synthesizer")
    validate_tool_call_allowed("research_canvas", "direct_answer")
    validate_tool_call_allowed("research_canvas", "answer_reviser")
    validate_tool_call_allowed("research_canvas", "deep_task_synthesizer")
    validate_tool_call_allowed("research_canvas", "finalizer")

    try:
        validate_tool_call_allowed("research_canvas", "retrieval_worker")
    except ValueError as exc:
        assert "research_canvas is not allowed from caller node retrieval_worker" in str(exc)
    else:
        raise AssertionError("Expected disallowed caller node to raise")

    try:
        validate_tool_call_allowed("research_canvas", "deep_research_subagent")
    except ValueError as exc:
        assert "research_canvas is not allowed from caller node deep_research_subagent" in str(exc)
    else:
        raise AssertionError("Expected disallowed caller node to raise")

    try:
        validate_tool_call_allowed("search_knowledge", "thread_conversation_history_worker")
    except ValueError as exc:
        assert "search_knowledge is not allowed from caller node thread_conversation_history_worker" in str(exc)
        assert "retrieval_worker" in str(exc)
    else:
        raise AssertionError("Expected disallowed caller node to raise")

    try:
        validate_tool_call_allowed("unknown_tool", "retrieval_worker")
    except ValueError as exc:
        assert "Unknown tool contract: unknown_tool" in str(exc)
    else:
        raise AssertionError("Expected unknown tool contract to raise")


def test_tool_contracts_endpoint(api_client):
    response = api_client.get("/api/tools/contracts")

    assert response.status_code == 200
    tools = response.json()["tools"]
    by_name = {tool["tool_name"]: tool for tool in tools}

    assert by_name["search_knowledge"]["id"] == "document_search_knowledge"
    assert by_name["search_knowledge"]["display_name"] == "Search Knowledge"
    assert by_name["search_knowledge"]["allowed_caller_nodes"] == ["retrieval_worker", "deep_research_subagent", "context_loader"]
    assert by_name["search_knowledge"]["artifact_keys"] == ["matches", "readiness", "continuation"]
    assert "missing_thread_context" in by_name["search_knowledge"]["warning_codes"]
    assert by_name["search_durable_memory"]["id"] == "durable_memory"
    assert by_name["search_durable_memory"]["allowed_caller_nodes"] == [
        "durable_memory_worker",
        "deep_research_subagent",
        "context_loader",
    ]
    assert by_name["search_web"]["category"] == "web"
    assert "web_search_disabled" in by_name["search_web"]["warning_codes"]
