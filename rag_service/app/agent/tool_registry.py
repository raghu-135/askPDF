"""
tool_registry.py - Single source of truth for user-facing tool metadata.

This powers:
  - Tool catalog in the UI
  - Tool playbook injected into the system prompt

Keep this file DRY and free of runtime imports to avoid cycles.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List

from app.agent.tool_contract import ToolWarningCode
from app.product_orchestration.enums import NodeCapability, NodeCategory, ToolContractId, ToolName, WorkflowNodeType


NODE_CONTEXT_LOADER = WorkflowNodeType.CONTEXT_LOADER.value
NODE_ROUTER = WorkflowNodeType.ROUTER.value
NODE_PLANNER = WorkflowNodeType.PLANNER.value
NODE_RETRIEVAL_WORKER = WorkflowNodeType.RETRIEVAL_WORKER.value
NODE_THREAD_CONVERSATION_HISTORY_WORKER = WorkflowNodeType.THREAD_CONVERSATION_HISTORY_WORKER.value
NODE_DURABLE_MEMORY_WORKER = WorkflowNodeType.DURABLE_MEMORY_WORKER.value
NODE_THREAD_EVENTS_WORKER = WorkflowNodeType.THREAD_EVENTS_WORKER.value
NODE_WEB_WORKER = WorkflowNodeType.WEB_WORKER.value
NODE_EVIDENCE_EVALUATOR = WorkflowNodeType.EVIDENCE_EVALUATOR.value
NODE_REPLANNER = WorkflowNodeType.REPLANNER.value
NODE_DIRECT_ANSWER = WorkflowNodeType.DIRECT_ANSWER.value
NODE_SYNTHESIZER = WorkflowNodeType.SYNTHESIZER.value
NODE_ANSWER_REVISER = WorkflowNodeType.ANSWER_REVISER.value
NODE_FINALIZER = WorkflowNodeType.FINALIZER.value
NODE_DEEP_RESEARCH_SUBAGENT = WorkflowNodeType.DEEP_RESEARCH_SUBAGENT.value
NODE_DEEP_TASK_SYNTHESIZER = WorkflowNodeType.DEEP_TASK_SYNTHESIZER.value

# Nodes that prefetch document visuals or publish canvases (PdfFigure) during synthesis.
CANVAS_SYNTHESIS_CALLER_NODES = [
    NODE_SYNTHESIZER,
    NODE_DIRECT_ANSWER,
    NODE_ANSWER_REVISER,
    NODE_DEEP_TASK_SYNTHESIZER,
    NODE_FINALIZER,
]

CAT_CONTEXT = NodeCategory.CONTEXT.value
CAT_CONTROL = NodeCategory.CONTROL.value
CAT_RETRIEVAL = NodeCategory.RETRIEVAL.value
CAT_THREAD_CONVERSATION_HISTORY = NodeCategory.THREAD_CONVERSATION_HISTORY.value
CAT_DURABLE_MEMORY = NodeCategory.DURABLE_MEMORY.value
CAT_THREAD_EVENTS = NodeCategory.THREAD_EVENTS.value
CAT_WEB = NodeCategory.WEB.value
CAT_BROWSER = NodeCategory.BROWSER.value
CAT_EXTERNAL_RESEARCH = NodeCategory.EXTERNAL_RESEARCH.value
CAT_ANSWER = NodeCategory.ANSWER.value

CAP_CONTEXT_PREFETCH = NodeCapability.CONTEXT_PREFETCH.value
CAP_ROUTE_INTENT = NodeCapability.ROUTE_INTENT.value
CAP_CLARIFY = NodeCapability.CLARIFY.value
CAP_RETRIEVAL_DOCUMENT = NodeCapability.RETRIEVAL_DOCUMENT.value
CAP_RETRIEVAL_THREAD_CONVERSATION_HISTORY = NodeCapability.RETRIEVAL_THREAD_CONVERSATION_HISTORY.value
CAP_RETRIEVAL_DURABLE_MEMORY = NodeCapability.RETRIEVAL_DURABLE_MEMORY.value
CAP_RETRIEVAL_THREAD_EVENTS = NodeCapability.RETRIEVAL_THREAD_EVENTS.value
CAP_RETRIEVAL_WEB = NodeCapability.RETRIEVAL_WEB.value
CAP_EXTERNAL_RESEARCH = NodeCapability.EXTERNAL_RESEARCH.value
CAP_ANSWER_DIRECT = NodeCapability.ANSWER_DIRECT.value
CAP_ANSWER_SYNTHESIZE = NodeCapability.ANSWER_SYNTHESIZE.value
CAP_REVISE_ANSWER = NodeCapability.REVISE_ANSWER.value
CAP_TASK_SYNTHESIZE = NodeCapability.TASK_SYNTHESIZE.value

TOOL_THREAD_SHAPE = ToolContractId.THREAD_SHAPE.value
TOOL_THREAD_CONVERSATION_HISTORY = ToolContractId.THREAD_CONVERSATION_HISTORY.value
TOOL_DURABLE_MEMORY = ToolContractId.DURABLE_MEMORY.value
TOOL_THREAD_EVENTS = ToolContractId.THREAD_EVENTS.value
TOOL_LIVE_WEB_RECON = ToolContractId.LIVE_WEB_RECON.value
TOOL_WIKIPEDIA_REFERENCE = ToolContractId.WIKIPEDIA_REFERENCE.value
TOOL_WIKIDATA_REFERENCE = ToolContractId.WIKIDATA_REFERENCE.value
TOOL_ARXIV_RESEARCH = ToolContractId.ARXIV_RESEARCH.value
TOOL_PUBMED_RESEARCH = ToolContractId.PUBMED_RESEARCH.value
TOOL_SEMANTIC_SCHOLAR_RESEARCH = ToolContractId.SEMANTIC_SCHOLAR_RESEARCH.value
TOOL_STACKEXCHANGE_REFERENCE = ToolContractId.STACKEXCHANGE_REFERENCE.value
TOOL_YAHOO_FINANCE_NEWS = ToolContractId.YAHOO_FINANCE_NEWS.value
TOOL_CLARIFY_INTENT = ToolContractId.CLARIFY_INTENT.value
TOOL_RESEARCH_CANVAS_PUBLISH = ToolContractId.RESEARCH_CANVAS_PUBLISH.value
TOOL_BROWSER_NAVIGATE = ToolContractId.BROWSER_NAVIGATE.value
TOOL_BROWSER_SNAPSHOT = ToolContractId.BROWSER_SNAPSHOT.value
TOOL_BROWSER_ACT = ToolContractId.BROWSER_ACT.value
TOOL_BROWSER_READ = ToolContractId.BROWSER_READ.value
TOOL_BROWSER_SAVE_TO_THREAD = ToolContractId.BROWSER_SAVE_TO_THREAD.value

TOOL_NAME_GET_THREAD_SHAPE = ToolName.GET_THREAD_SHAPE.value
TOOL_NAME_SEARCH_THREAD_CONVERSATION_HISTORY = ToolName.SEARCH_THREAD_CONVERSATION_HISTORY.value
TOOL_NAME_SEARCH_DURABLE_MEMORY = ToolName.SEARCH_DURABLE_MEMORY.value
TOOL_NAME_SEARCH_THREAD_EVENTS = ToolName.SEARCH_THREAD_EVENTS.value
TOOL_NAME_SEARCH_WEB = ToolName.SEARCH_WEB.value
TOOL_NAME_WIKIPEDIA = ToolName.WIKIPEDIA.value
TOOL_NAME_WIKIDATA = ToolName.WIKIDATA.value
TOOL_NAME_ARXIV = ToolName.ARXIV.value
TOOL_NAME_PUB_MED = ToolName.PUB_MED.value
TOOL_NAME_PUBMED = ToolName.PUBMED.value
TOOL_NAME_SEMANTIC_SCHOLAR_LEGACY = ToolName.SEMANTIC_SCHOLAR_LEGACY.value
TOOL_NAME_SEMANTIC_SCHOLAR = ToolName.SEMANTIC_SCHOLAR.value
TOOL_NAME_STACK_EXCHANGE = ToolName.STACK_EXCHANGE.value
TOOL_NAME_YAHOO_FINANCE_NEWS = ToolName.YAHOO_FINANCE_NEWS.value
TOOL_NAME_ASK_FOR_CLARIFICATION = ToolName.ASK_FOR_CLARIFICATION.value
TOOL_NAME_PUBLISH_CANVAS = ToolName.PUBLISH_CANVAS.value
TOOL_NAME_BROWSER_NAVIGATE = ToolName.BROWSER_NAVIGATE.value
TOOL_NAME_BROWSER_SNAPSHOT = ToolName.BROWSER_SNAPSHOT.value
TOOL_NAME_BROWSER_ACT = ToolName.BROWSER_ACT.value
TOOL_NAME_BROWSER_READ = ToolName.BROWSER_READ.value
TOOL_NAME_BROWSER_SAVE_TO_THREAD = ToolName.BROWSER_SAVE_TO_THREAD.value


TOOL_CONTRACT_METADATA: Dict[str, Dict[str, Any]] = {
    TOOL_NAME_GET_THREAD_SHAPE: {
        "id": TOOL_THREAD_SHAPE,
        "category": CAT_CONTEXT,
        "allowed_caller_nodes": [NODE_CONTEXT_LOADER, NODE_ROUTER, NODE_RETRIEVAL_WORKER, NODE_THREAD_CONVERSATION_HISTORY_WORKER, NODE_DURABLE_MEMORY_WORKER, NODE_THREAD_EVENTS_WORKER],
        "allowed_node_types": [NODE_CONTEXT_LOADER, NODE_ROUTER, NODE_RETRIEVAL_WORKER, NODE_THREAD_CONVERSATION_HISTORY_WORKER, NODE_DURABLE_MEMORY_WORKER, NODE_THREAD_EVENTS_WORKER],
        "required_node_capabilities": [CAP_CONTEXT_PREFETCH, CAP_ROUTE_INTENT, CAP_RETRIEVAL_DOCUMENT, CAP_RETRIEVAL_THREAD_CONVERSATION_HISTORY, CAP_RETRIEVAL_DURABLE_MEMORY, CAP_RETRIEVAL_THREAD_EVENTS],
        "artifact_keys": [TOOL_THREAD_SHAPE],
        "warning_codes": [ToolWarningCode.MISSING_THREAD_ID],
    },
    "search_knowledge": {
        "id": "document_search_knowledge",
        "category": CAT_RETRIEVAL,
        "allowed_caller_nodes": [NODE_RETRIEVAL_WORKER, NODE_DEEP_RESEARCH_SUBAGENT],
        "allowed_node_types": [NODE_RETRIEVAL_WORKER, NODE_DEEP_RESEARCH_SUBAGENT],
        "required_node_capabilities": [CAP_RETRIEVAL_DOCUMENT],
        "artifact_keys": ["matches", "readiness", "continuation"],
        "warning_codes": [ToolWarningCode.MISSING_THREAD_CONTEXT, ToolWarningCode.NO_THREAD_DOCUMENTS, ToolWarningCode.MISSING_DOCUMENT_VECTORS, ToolWarningCode.NO_RELEVANT_CONTENT, ToolWarningCode.RESPONSE_TRUNCATED],
    },
    "inspect_document": {
        "id": "document_inspection",
        "category": CAT_RETRIEVAL,
        "allowed_caller_nodes": [NODE_RETRIEVAL_WORKER, NODE_DEEP_RESEARCH_SUBAGENT],
        "allowed_node_types": [NODE_RETRIEVAL_WORKER, NODE_DEEP_RESEARCH_SUBAGENT],
        "required_node_capabilities": [CAP_RETRIEVAL_DOCUMENT],
        "artifact_keys": ["outline", "tags", "valid_expansion_targets", "continuation"],
        "warning_codes": [ToolWarningCode.MISSING_THREAD_CONTEXT, ToolWarningCode.MISSING_DOCUMENT_VECTORS],
    },
    "view_pdf_page": {
        "id": "document_pdf_page_view",
        "category": CAT_RETRIEVAL,
        "allowed_caller_nodes": [NODE_RETRIEVAL_WORKER, NODE_DEEP_RESEARCH_SUBAGENT],
        "allowed_node_types": [NODE_RETRIEVAL_WORKER, NODE_DEEP_RESEARCH_SUBAGENT],
        "required_node_capabilities": [CAP_RETRIEVAL_DOCUMENT],
        "artifact_keys": ["render", "mcp_media"],
        "warning_codes": [ToolWarningCode.MISSING_THREAD_CONTEXT, ToolWarningCode.MISSING_DOCUMENT_VECTORS],
    },
    "read_context": {
        "id": "document_context",
        "category": CAT_RETRIEVAL,
        "allowed_caller_nodes": [NODE_RETRIEVAL_WORKER, NODE_DEEP_RESEARCH_SUBAGENT],
        "allowed_node_types": [NODE_RETRIEVAL_WORKER, NODE_DEEP_RESEARCH_SUBAGENT],
        "required_node_capabilities": [CAP_RETRIEVAL_DOCUMENT],
        "artifact_keys": [
            "original_evidence_source_id",
            "page_coverage",
            "coverage_gaps",
            "continuation",
            "readiness",
        ],
        "warning_codes": [
            ToolWarningCode.MISSING_THREAD_CONTEXT,
            ToolWarningCode.NO_RELEVANT_CONTENT,
            ToolWarningCode.MISSING_DOCUMENT_VECTORS,
            ToolWarningCode.RESPONSE_TRUNCATED,
        ],
    },
    TOOL_NAME_SEARCH_THREAD_CONVERSATION_HISTORY: {
        "id": TOOL_THREAD_CONVERSATION_HISTORY,
        "category": CAT_THREAD_CONVERSATION_HISTORY,
        "allowed_caller_nodes": [NODE_THREAD_CONVERSATION_HISTORY_WORKER],
        "allowed_node_types": [NODE_THREAD_CONVERSATION_HISTORY_WORKER],
        "required_node_capabilities": [CAP_RETRIEVAL_THREAD_CONVERSATION_HISTORY],
        "artifact_keys": ["used_chat_ids"],
        "warning_codes": [ToolWarningCode.MISSING_THREAD_CONTEXT, ToolWarningCode.NO_RELEVANT_CONVERSATION_HISTORY],
    },
    TOOL_NAME_SEARCH_DURABLE_MEMORY: {
        "id": TOOL_DURABLE_MEMORY,
        "category": CAT_DURABLE_MEMORY,
        "allowed_caller_nodes": [NODE_DURABLE_MEMORY_WORKER],
        "allowed_node_types": [NODE_DURABLE_MEMORY_WORKER],
        "required_node_capabilities": [CAP_RETRIEVAL_DURABLE_MEMORY],
        "artifact_keys": ["memory_refs", "memory_scopes", "memory_scope_policy"],
        "warning_codes": [ToolWarningCode.MISSING_THREAD_CONTEXT, ToolWarningCode.NO_RELEVANT_MEMORY],
    },
    TOOL_NAME_SEARCH_THREAD_EVENTS: {
        "id": TOOL_THREAD_EVENTS,
        "category": CAT_THREAD_EVENTS,
        "allowed_caller_nodes": [NODE_THREAD_EVENTS_WORKER],
        "allowed_node_types": [NODE_THREAD_EVENTS_WORKER],
        "required_node_capabilities": [CAP_RETRIEVAL_THREAD_EVENTS],
        "artifact_keys": ["timeline_events"],
        "warning_codes": [ToolWarningCode.MISSING_THREAD_CONTEXT, ToolWarningCode.NO_TIMELINE_EVENTS],
    },
    TOOL_NAME_SEARCH_WEB: {
        "id": TOOL_LIVE_WEB_RECON,
        "category": CAT_WEB,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_RETRIEVAL_WEB],
        "artifact_keys": ["web_sources"],
        "warning_codes": [ToolWarningCode.WEB_SEARCH_DISABLED, ToolWarningCode.NO_USABLE_WEB_RESULTS],
    },
    TOOL_NAME_BROWSER_NAVIGATE: {
        "id": TOOL_BROWSER_NAVIGATE,
        "category": CAT_BROWSER,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_RETRIEVAL_WEB],
        "artifact_keys": ["browser_page"],
        "warning_codes": [ToolWarningCode.BROWSER_ACCESS_DISABLED],
    },
    TOOL_NAME_BROWSER_SNAPSHOT: {
        "id": TOOL_BROWSER_SNAPSHOT,
        "category": CAT_BROWSER,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_RETRIEVAL_WEB],
        "artifact_keys": ["browser_state", "browser_screenshot_b64", "browser_page_text"],
        "warning_codes": [
            ToolWarningCode.BROWSER_ACCESS_DISABLED,
            ToolWarningCode.BROWSER_DESKTOP_CONTROL_UNAVAILABLE,
        ],
    },
    TOOL_NAME_BROWSER_ACT: {
        "id": TOOL_BROWSER_ACT,
        "category": CAT_BROWSER,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_RETRIEVAL_WEB],
        "artifact_keys": ["browser_control_result"],
        "warning_codes": [
            ToolWarningCode.BROWSER_ACCESS_DISABLED,
            ToolWarningCode.BROWSER_DESKTOP_CONTROL_UNAVAILABLE,
        ],
    },
    TOOL_NAME_BROWSER_READ: {
        "id": TOOL_BROWSER_READ,
        "category": CAT_BROWSER,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_RETRIEVAL_WEB],
        "artifact_keys": ["browser_page_text"],
        "warning_codes": [ToolWarningCode.BROWSER_ACCESS_DISABLED],
    },
    TOOL_NAME_BROWSER_SAVE_TO_THREAD: {
        "id": TOOL_BROWSER_SAVE_TO_THREAD,
        "category": CAT_BROWSER,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_RETRIEVAL_WEB],
        "artifact_keys": ["browser_capture"],
        "warning_codes": [ToolWarningCode.BROWSER_ACCESS_DISABLED, ToolWarningCode.INDEXING_IN_PROGRESS],
    },
    TOOL_NAME_WIKIPEDIA: {
        "id": TOOL_WIKIPEDIA_REFERENCE,
        "category": CAT_EXTERNAL_RESEARCH,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_EXTERNAL_RESEARCH],
        "artifact_keys": ["provider_tool"],
        "warning_codes": [ToolWarningCode.EMPTY_EXTERNAL_TOOL_RESULT],
    },
    TOOL_NAME_WIKIDATA: {
        "id": TOOL_WIKIDATA_REFERENCE,
        "category": CAT_EXTERNAL_RESEARCH,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_EXTERNAL_RESEARCH],
        "artifact_keys": ["provider_tool"],
        "warning_codes": [ToolWarningCode.EMPTY_EXTERNAL_TOOL_RESULT],
    },
    TOOL_NAME_ARXIV: {
        "id": TOOL_ARXIV_RESEARCH,
        "category": CAT_EXTERNAL_RESEARCH,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_EXTERNAL_RESEARCH],
        "artifact_keys": ["provider_tool"],
        "warning_codes": [ToolWarningCode.EMPTY_EXTERNAL_TOOL_RESULT],
    },
    TOOL_NAME_PUB_MED: {
        "id": TOOL_PUBMED_RESEARCH,
        "category": CAT_EXTERNAL_RESEARCH,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_EXTERNAL_RESEARCH],
        "artifact_keys": ["provider_tool"],
        "warning_codes": [ToolWarningCode.EMPTY_EXTERNAL_TOOL_RESULT],
    },
    TOOL_NAME_PUBMED: {
        "id": TOOL_PUBMED_RESEARCH,
        "category": CAT_EXTERNAL_RESEARCH,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_EXTERNAL_RESEARCH],
        "artifact_keys": ["provider_tool"],
        "warning_codes": [ToolWarningCode.EMPTY_EXTERNAL_TOOL_RESULT],
    },
    TOOL_NAME_SEMANTIC_SCHOLAR_LEGACY: {
        "id": TOOL_SEMANTIC_SCHOLAR_RESEARCH,
        "category": CAT_EXTERNAL_RESEARCH,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_EXTERNAL_RESEARCH],
        "artifact_keys": ["provider_tool"],
        "warning_codes": [ToolWarningCode.EMPTY_EXTERNAL_TOOL_RESULT],
    },
    TOOL_NAME_SEMANTIC_SCHOLAR: {
        "id": TOOL_SEMANTIC_SCHOLAR_RESEARCH,
        "category": CAT_EXTERNAL_RESEARCH,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_EXTERNAL_RESEARCH],
        "artifact_keys": ["provider_tool"],
        "warning_codes": [ToolWarningCode.EMPTY_EXTERNAL_TOOL_RESULT],
    },
    TOOL_NAME_STACK_EXCHANGE: {
        "id": TOOL_STACKEXCHANGE_REFERENCE,
        "category": CAT_EXTERNAL_RESEARCH,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_EXTERNAL_RESEARCH],
        "artifact_keys": ["provider_tool"],
        "warning_codes": [ToolWarningCode.EMPTY_EXTERNAL_TOOL_RESULT],
    },
    TOOL_NAME_YAHOO_FINANCE_NEWS: {
        "id": TOOL_YAHOO_FINANCE_NEWS,
        "category": CAT_EXTERNAL_RESEARCH,
        "allowed_caller_nodes": [NODE_WEB_WORKER],
        "allowed_node_types": [NODE_WEB_WORKER],
        "required_node_capabilities": [CAP_EXTERNAL_RESEARCH],
        "artifact_keys": ["provider_tool"],
        "warning_codes": [ToolWarningCode.EMPTY_EXTERNAL_TOOL_RESULT],
    },
    TOOL_NAME_PUBLISH_CANVAS: {
        "id": TOOL_RESEARCH_CANVAS_PUBLISH,
        "category": CAT_ANSWER,
        "allowed_caller_nodes": list(CANVAS_SYNTHESIS_CALLER_NODES),
        "allowed_node_types": list(CANVAS_SYNTHESIS_CALLER_NODES),
        "required_node_capabilities": [CAP_ANSWER_SYNTHESIZE, CAP_ANSWER_DIRECT, CAP_REVISE_ANSWER, CAP_TASK_SYNTHESIZE],
        "artifact_keys": ["canvas"],
        "warning_codes": [],
    },
    TOOL_NAME_ASK_FOR_CLARIFICATION: {
        "id": TOOL_CLARIFY_INTENT,
        "category": CAT_CONTROL,
        "allowed_caller_nodes": [NODE_ROUTER, NODE_PLANNER, NODE_EVIDENCE_EVALUATOR, NODE_REPLANNER, NODE_FINALIZER],
        "allowed_node_types": [NODE_ROUTER, NODE_PLANNER, NODE_EVIDENCE_EVALUATOR, NODE_REPLANNER, NODE_FINALIZER],
        "required_node_capabilities": [CAP_CLARIFY],
        "artifact_keys": [],
        "warning_codes": [],
    },
}

# Deep research uses the existing contracts through one profile-gated node.
# Profile grants are intersected at runtime; adding this caller does not grant a
# tool unless the frozen workflow and selected profile both allow it.
for _deep_tool_name in (
    "search_knowledge",
    "inspect_document",
    "view_pdf_page",
    "read_context",
    TOOL_NAME_SEARCH_THREAD_CONVERSATION_HISTORY,
    TOOL_NAME_SEARCH_DURABLE_MEMORY,
    TOOL_NAME_SEARCH_THREAD_EVENTS,
    TOOL_NAME_SEARCH_WEB,
    TOOL_NAME_WIKIPEDIA,
    TOOL_NAME_WIKIDATA,
    TOOL_NAME_ARXIV,
    TOOL_NAME_PUB_MED,
    TOOL_NAME_PUBMED,
    TOOL_NAME_SEMANTIC_SCHOLAR_LEGACY,
    TOOL_NAME_SEMANTIC_SCHOLAR,
    TOOL_NAME_STACK_EXCHANGE,
    TOOL_NAME_YAHOO_FINANCE_NEWS,
    TOOL_NAME_BROWSER_NAVIGATE,
    TOOL_NAME_BROWSER_SNAPSHOT,
    TOOL_NAME_BROWSER_ACT,
    TOOL_NAME_BROWSER_READ,
    TOOL_NAME_BROWSER_SAVE_TO_THREAD,
):
    _deep_contract = TOOL_CONTRACT_METADATA[_deep_tool_name]
    _deep_contract["allowed_caller_nodes"] = list(dict.fromkeys([
        *(_deep_contract.get("allowed_caller_nodes") or []),
        NODE_DEEP_RESEARCH_SUBAGENT,
    ]))
    _deep_contract["allowed_node_types"] = list(dict.fromkeys([
        *(_deep_contract.get("allowed_node_types") or []),
        NODE_DEEP_RESEARCH_SUBAGENT,
    ]))

# Context loader prefetches bounded evidence via MCP before routing (langgraph_runtime graph.context_loader).
for _prefetch_tool_name in (
    "search_knowledge",
    TOOL_NAME_SEARCH_THREAD_CONVERSATION_HISTORY,
    TOOL_NAME_SEARCH_DURABLE_MEMORY,
    TOOL_NAME_SEARCH_WEB,
):
    _prefetch_contract = TOOL_CONTRACT_METADATA[_prefetch_tool_name]
    _prefetch_contract["allowed_caller_nodes"] = list(dict.fromkeys([
        *(_prefetch_contract.get("allowed_caller_nodes") or []),
        NODE_CONTEXT_LOADER,
    ]))
    _prefetch_contract["allowed_node_types"] = list(dict.fromkeys([
        *(_prefetch_contract.get("allowed_node_types") or []),
        NODE_CONTEXT_LOADER,
    ]))
    _prefetch_contract["required_node_capabilities"] = list(dict.fromkeys([
        *(_prefetch_contract.get("required_node_capabilities") or []),
        CAP_CONTEXT_PREFETCH,
    ]))

# Canvas synthesis prefetches inspect_document / view_pdf_page metadata for PdfFigure.
for _canvas_doc_tool_name in ("inspect_document", "view_pdf_page"):
    _canvas_doc_contract = TOOL_CONTRACT_METADATA[_canvas_doc_tool_name]
    _canvas_doc_contract["allowed_caller_nodes"] = list(dict.fromkeys([
        *(_canvas_doc_contract.get("allowed_caller_nodes") or []),
        *CANVAS_SYNTHESIS_CALLER_NODES,
    ]))
    _canvas_doc_contract["allowed_node_types"] = list(dict.fromkeys([
        *(_canvas_doc_contract.get("allowed_node_types") or []),
        *CANVAS_SYNTHESIS_CALLER_NODES,
    ]))


def get_tool_contract_metadata(tool_name: str) -> Dict[str, Any]:
    """Return contract metadata for a canonical tool name."""

    contract = TOOL_CONTRACT_METADATA.get(tool_name)
    if not contract:
        return {}
    record = {"tool_name": tool_name, **contract}
    record["warning_codes"] = [
        item.value if isinstance(item, ToolWarningCode) else str(item)
        for item in record.get("warning_codes", [])
        if item
    ]
    friendly = TOOL_FRIENDLY_CONFIG.get(tool_name) or {}
    for key in ("display_name", "description"):
        if key in friendly:
            record[key] = friendly[key]
    return deepcopy(record)


def list_tool_contract_metadata() -> List[Dict[str, Any]]:
    """Return all known tool contract records sorted by canonical tool name."""

    records = []
    for tool_name, metadata in sorted(TOOL_CONTRACT_METADATA.items()):
        records.append(get_tool_contract_metadata(tool_name))
    return records


def collect_tool_contract_metadata_errors(records: List[Dict[str, Any]] | None = None) -> list[str]:
    """Return shape errors for the tool contract registry."""

    errors: list[str] = []
    source = records if isinstance(records, list) else list_tool_contract_metadata()
    for index, record in enumerate(source):
        if not isinstance(record, dict):
            errors.append(f"tool contract record {index} must be an object")
            continue
        tool_name = record.get("tool_name")
        prefix = str(tool_name) if isinstance(tool_name, str) and tool_name else f"tool contract record {index}"
        for key in ("tool_name", "id", "category"):
            if not isinstance(record.get(key), str) or not record.get(key):
                errors.append(f"{prefix}.{key} must be a non-empty string")
        for key in (
            "allowed_caller_nodes",
            "allowed_node_types",
            "required_node_capabilities",
            "artifact_keys",
            "warning_codes",
        ):
            value = record.get(key)
            if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
                errors.append(f"{prefix}.{key} must be a list of non-empty strings")
        if not record.get("allowed_node_types") and not record.get("required_node_capabilities"):
            errors.append(f"{prefix} must declare allowed_node_types or required_node_capabilities")
    return errors


def known_tool_contract_ids() -> set[str]:
    """Public tool IDs allowed in versioned agent workflow specs."""

    return {
        metadata["id"]
        for metadata in TOOL_CONTRACT_METADATA.values()
        if isinstance(metadata, dict) and metadata.get("id")
    }


def get_tool_contract_id(tool_name: str) -> str:
    """Return the public contract ID for a canonical tool name."""

    contract = TOOL_CONTRACT_METADATA.get(tool_name)
    if not contract or not contract.get("id"):
        raise ValueError(f"Unknown tool contract: {tool_name}")
    return str(contract["id"])


def tool_contracts_by_id() -> Dict[str, List[Dict[str, Any]]]:
    """Return contract metadata grouped by public contract ID."""

    records: Dict[str, List[Dict[str, Any]]] = {}
    for tool_name in TOOL_CONTRACT_METADATA:
        metadata = get_tool_contract_metadata(tool_name)
        contract_id = metadata.get("id")
        if isinstance(contract_id, str) and contract_id:
            records.setdefault(contract_id, []).append(metadata)
    return records


def validate_tool_call_allowed(
    tool_name: str,
    caller_node: str,
    *,
    caller_node_type: str | None = None,
    caller_capabilities: List[str] | None = None,
) -> None:
    """Raise when a graph node attempts to call a tool outside its contract."""

    contract = TOOL_CONTRACT_METADATA.get(tool_name)
    if not contract:
        raise ValueError(f"Unknown tool contract: {tool_name}")
    allowed_nodes = contract.get("allowed_caller_nodes") or []
    if caller_node in allowed_nodes:
        return

    allowed_node_types = contract.get("allowed_node_types") or []
    if caller_node_type and caller_node_type in allowed_node_types:
        return

    required_capabilities = set(contract.get("required_node_capabilities") or [])
    capabilities = set(caller_capabilities or [])
    if required_capabilities and capabilities.intersection(required_capabilities):
        return

    raise ValueError(
        f"Tool {tool_name} is not allowed from caller node {caller_node}; "
        f"allowed caller nodes: {', '.join(allowed_nodes) or 'none'}"
    )


TOOL_FRIENDLY_CONFIG = {
    "search_knowledge": {
        "id": "document_search_knowledge",
        "display_name": "Search Knowledge",
        "description": "Search attached PDFs at document, section, or precise chunk level. Use chunk for direct evidence, document or section for structural discovery, then read_context to expand a returned source.",
        "default_prompt": "Search attached documents directly. Use level=chunk for precise evidence, level=section or document for discovery, and pass document_id or typed filters only when they are relevant. Do not treat outline entries or tags as evidence. Ranked results include a source catalog; after tool_response_truncated, call read_context on omitted or tabular source_ids (expansion=table for tables, otherwise expansion=section). Do not repeat a similar search_knowledge query.",
        "mcp_server": "first_party_context", "mcp_tool": "search_knowledge", "mcp_enabled": True, "contract_version": "1",
    },
    "inspect_document": {
        "id": "document_inspection",
        "display_name": "Inspect Document",
        "description": "Inspect the heading outline, structural tags, pages, and valid section/table expansion targets of an attached PDF.",
        "default_prompt": "Use for broad document discovery or when the user names a section. Treat the returned outline and tags as navigation metadata, not supporting evidence; call read_context for evidence.",
        "mcp_server": "first_party_context", "mcp_tool": "inspect_document", "mcp_enabled": True, "contract_version": "1",
    },
    "view_pdf_page": {
        "id": "document_pdf_page_view",
        "display_name": "View PDF Page",
        "description": "Render a PDF page or Docling figure/table as a PNG for visual inspection (charts, axes, crops). Requires a vision-capable model.",
        "default_prompt": "Use before embedding PdfFigure when you need to verify chart values, table layout, or choose a region. Prefer asset_id from inspect_document.visual_assets; otherwise pass page with optional region=\"x0,y0,x1,y1\" normalized coordinates. Do not call when vision is unavailable.",
        "mcp_server": "first_party_context", "mcp_tool": "view_pdf_page", "mcp_enabled": True, "contract_version": "1",
    },
    "read_context": {
        "id": "document_context",
        "display_name": "Read Context",
        "description": "Read document evidence with bounded token budget and continuation. Use source_id to expand a search_knowledge hit (chunk/section/table). Use document_id plus pages when the user names page numbers or ranges.",
        "default_prompt": "Provide exactly one target: source_id (from search_knowledge) with optional expansion=chunk|section|table, OR document_id with pages (e.g. \"8-10\" or [8,9,10]) for page-specific reading—do not pass both. Keep token_budget within limits. On continuation, pass artifacts.continuation as cursor verbatim (never page_size, start, offset, or bare numbers). Prefer pages mode for paragraph-by-page work instead of search_knowledge.",
        "mcp_server": "first_party_context", "mcp_tool": "read_context", "mcp_enabled": True, "contract_version": "1",
    },
    TOOL_NAME_SEARCH_THREAD_CONVERSATION_HISTORY: {
        "id": TOOL_THREAD_CONVERSATION_HISTORY,
        "display_name": "Thread Conversation History",
        "description": "Semantic search across past Q/A pairs in this thread when the user asks what was previously discussed or decided. Use this for topical recall where ordering is not the main question. Do not use it for first/latest/earlier/since/before/after questions; use search_thread_events for temporal reasoning.",
        "default_prompt": "Use for non-temporal recall of prior discussion, decisions, or answers about a topic. Avoid using it merely to reread recent turns already present in prefetch. Prefer search_thread_events for chronological questions.",
    },
    TOOL_NAME_SEARCH_DURABLE_MEMORY: {
        "id": TOOL_DURABLE_MEMORY,
        "display_name": "Durable Memory",
        "description": "Policy-scoped search across durable user, project, and thread memories. Use this when shared project facts, durable preferences, or remembered instructions may answer the request. This does not search raw chat turns.",
        "default_prompt": "Use for durable remembered facts and preferences across the thread/project/user scopes allowed by settings. Prefer conversation history when the user asks what was said earlier in this exact thread.",
    },
    TOOL_NAME_SEARCH_THREAD_EVENTS: {
        "id": TOOL_THREAD_EVENTS,
        "display_name": "Thread Events",
        "description": "Search timestamped timeline events across conversation memory, document added-to-thread time, and cached web evidence. Use this for earliest/latest/first/earlier/since/before/after questions or when mixed-source ordering matters. It returns source-specific timestamps plus derived timeline_event_at and timeline_event_type; document timestamps mean added to this thread, not document publication time.",
        "default_prompt": "Use when the answer depends on chronology, recency, sequence, or comparing event times across conversation, documents, and cached web. Set order=oldest for first/earliest, order=newest for latest/recent, and sources to narrow the search when the user names a source class. Do not use it for ordinary semantic evidence lookup where time is irrelevant.",
    },
    TOOL_NAME_SEARCH_WEB: {
        "id": TOOL_LIVE_WEB_RECON,
        "display_name": "Internet Search",
        "description": "Live web search for external or time-sensitive information; cached to the thread.",
        "default_prompt": "Use when information is outside the uploaded documents or likely time-sensitive. Run in parallel with document search when enabled.",
    },
    TOOL_NAME_BROWSER_NAVIGATE: {
        "id": TOOL_BROWSER_NAVIGATE,
        "display_name": "Browser Navigate",
        "description": "Open a full http:// or https:// URL in the shared workbench browser (never a search query).",
        "default_prompt": "Use with argument url set to a complete http or https URL. Do not pass search queries, page titles, or keywords; use search_web for search.",
        "mcp_server": "first_party_browser",
        "mcp_tool": "browser_navigate",
        "mcp_enabled": True,
        "contract_version": "1",
    },
    TOOL_NAME_BROWSER_SNAPSHOT: {
        "id": TOOL_BROWSER_SNAPSHOT,
        "display_name": "Browser Snapshot",
        "description": "Capture visible page text and a desktop screenshot from the workbench browser.",
        "default_prompt": "Use after navigation to inspect the visible page and desktop state before acting.",
        "mcp_server": "first_party_browser",
        "mcp_tool": "browser_snapshot",
        "mcp_enabled": True,
        "contract_version": "1",
    },
    TOOL_NAME_BROWSER_ACT: {
        "id": TOOL_BROWSER_ACT,
        "display_name": "Browser Act",
        "description": "Click, type, scroll, or send keys on the shared workbench browser.",
        "default_prompt": "Use for interactive steps after browser_snapshot. Prefer precise coordinates when known.",
        "mcp_server": "first_party_browser",
        "mcp_tool": "browser_act",
        "mcp_enabled": True,
        "contract_version": "1",
    },
    TOOL_NAME_BROWSER_READ: {
        "id": TOOL_BROWSER_READ,
        "display_name": "Browser Read",
        "description": "Read plain text from the active workbench browser page.",
        "default_prompt": "Use for lightweight text extraction from the active tab.",
        "mcp_server": "first_party_browser",
        "mcp_tool": "browser_read",
        "mcp_enabled": True,
        "contract_version": "1",
    },
    TOOL_NAME_BROWSER_SAVE_TO_THREAD: {
        "id": TOOL_BROWSER_SAVE_TO_THREAD,
        "display_name": "Browser Save To Thread",
        "description": "Capture the active browser page as PDF and attach it to the thread.",
        "default_prompt": "Use when the active browser page should become durable thread evidence.",
        "mcp_server": "first_party_browser",
        "mcp_tool": "browser_save_to_thread",
        "mcp_enabled": True,
        "contract_version": "1",
    },
    TOOL_NAME_WIKIPEDIA: {
        "id": TOOL_WIKIPEDIA_REFERENCE,
        "display_name": "Wikipedia",
        "description": "Lookup concise encyclopedia-style background on people, places, organizations, concepts, and historical topics.",
        "default_prompt": "Use for stable background, definitions, and entity overviews. Input should be a short entity/topic query, not a full multi-part question. Good for orientation before synthesis; do not use as the only source for current events, specialized papers, financial news, or claims that must come from uploaded documents.",
        "mcp_server": "first_party_research",
        "mcp_tool": "wikipedia",
        "mcp_enabled": True,
        "contract_version": "1",
    },
    TOOL_NAME_WIKIDATA: {
        "id": TOOL_WIKIDATA_REFERENCE,
        "display_name": "Wikidata",
        "description": "Lookup structured entity facts from Wikidata.",
        "default_prompt": "Use for structured entity facts such as identifiers, entity type, relationships, dates, locations, creator/author, organization, occupation, and canonical metadata. Input should be an exact entity name or Wikidata QID, optionally with the fact needed. Prefer Wikipedia for narrative context; disclose if Wikidata returns sparse or ambiguous entity matches.",
    },
    TOOL_NAME_ARXIV: {
        "id": TOOL_ARXIV_RESEARCH,
        "display_name": "arXiv",
        "description": "Search arXiv for scientific and technical papers.",
        "default_prompt": "Use for preprints and papers in computer science, math, physics, quantitative biology, quantitative finance, statistics, electrical engineering, economics, and related technical fields. Input may be a concise keyword query, exact paper title, author/topic, or arXiv identifier. Do not use for biomedical-only literature when PubMed is a better fit.",
    },
    TOOL_NAME_PUB_MED: {
        "id": TOOL_PUBMED_RESEARCH,
        "display_name": "PubMed",
        "description": "Search PubMed for biomedical and life-sciences literature.",
        "default_prompt": "Use for biomedical, clinical, medicine, genetics, public-health, and life-sciences literature. Input should be a concise PubMed-style query with key concepts, conditions, interventions, genes, or outcomes; avoid very long natural-language prompts because the API wrapper truncates long queries. Summarize findings cautiously and avoid medical advice.",
    },
    TOOL_NAME_PUBMED: {
        "id": TOOL_PUBMED_RESEARCH,
        "display_name": "PubMed",
        "description": "Search PubMed for biomedical and life-sciences literature.",
        "default_prompt": "Use for biomedical, clinical, medicine, genetics, public-health, and life-sciences literature. Input should be a concise PubMed-style query with key concepts, conditions, interventions, genes, or outcomes; avoid very long natural-language prompts because the API wrapper truncates long queries. Summarize findings cautiously and avoid medical advice.",
    },
    TOOL_NAME_SEMANTIC_SCHOLAR_LEGACY: {
        "id": TOOL_SEMANTIC_SCHOLAR_RESEARCH,
        "display_name": "Semantic Scholar",
        "description": "Search Semantic Scholar for academic papers across disciplines.",
        "default_prompt": "Use for broad scholarly paper discovery across disciplines, especially when the field is not limited to arXiv or PubMed. Input should be a concise paper/topic/author query. Results commonly include title, abstract, venue, year, citations, IDs, authors, and open-access links when available; verify with arXiv/PubMed for field-specific depth.",
    },
    TOOL_NAME_SEMANTIC_SCHOLAR: {
        "id": TOOL_SEMANTIC_SCHOLAR_RESEARCH,
        "display_name": "Semantic Scholar",
        "description": "Search Semantic Scholar for academic papers across disciplines.",
        "default_prompt": "Use for broad scholarly paper discovery across disciplines, especially when the field is not limited to arXiv or PubMed. Input should be a concise paper/topic/author query. Results commonly include title, abstract, venue, year, citations, IDs, authors, and open-access links when available; verify with arXiv/PubMed for field-specific depth.",
    },
    TOOL_NAME_STACK_EXCHANGE: {
        "id": TOOL_STACKEXCHANGE_REFERENCE,
        "display_name": "StackExchange",
        "description": "Search Stack Overflow / StackExchange style technical Q&A.",
        "default_prompt": "Use for programming, debugging, command-line, library usage, library/framework behavior, and practical implementation questions. Input should be a concise technical query with the language/library/error. Treat answers as community Q&A evidence, not authoritative docs; prefer official docs or uploaded project files for final implementation decisions.",
    },
    TOOL_NAME_YAHOO_FINANCE_NEWS: {
        "id": TOOL_YAHOO_FINANCE_NEWS,
        "display_name": "Yahoo Finance News",
        "description": "Search Yahoo Finance news for a public company ticker.",
        "default_prompt": "Use for recent public-company finance/business news only after you know the listed ticker. Input must be only the ticker symbol, such as AAPL, MSFT, or NVDA; do not pass a company name, natural-language sentence, exchange name, or private company. If the user gives only a company name, first call search_web with a query like \"Nvidia stock ticker\" to find the ticker, then call yahoo_finance_news with just that ticker. If no public ticker exists, do not call this tool. Use for news context, not investment advice, valuation, real-time quotes, or private-company research.",
    },
    TOOL_NAME_PUBLISH_CANVAS: {
        "id": TOOL_RESEARCH_CANVAS_PUBLISH,
        "display_name": "Research Canvas",
        "description": "Create or update a sandboxed MDX/TSX research canvas (schema v2) on this thread.",
        "default_prompt": (
            "Use research_canvas to author durable canvases in the thread canvas_format (mdx or tsx). "
            "Operations: create (title + source), rewrite (canvas_id + source), str_replace (exact-once edit), view. "
            "Include <Cite id=\"src_…\"/> for every citation; only use cite ids from allowed_cite_ids / citation_catalog. "
            "After a successful create, mention the canvas title in the answer."
        ),
        "mcp_server": "first_party_context",
        "mcp_enabled": True,
        "contract_version": "2",
    },
    TOOL_NAME_ASK_FOR_CLARIFICATION: {
        "id": TOOL_CLARIFY_INTENT,
        "display_name": "Clarify Intent",
        "description": "Present 2–4 complete alternative questions for user selection.",
        "default_prompt": (
            "Use only when ambiguity would materially change the answer. Return plausible, "
            "self-contained questions that can be submitted exactly as written; never frame "
            "them as 'Did you mean', 'Are you asking', 'Do you want', or 'Do I want'."
        ),
    },
    TOOL_NAME_GET_THREAD_SHAPE: {
        "id": TOOL_THREAD_SHAPE,
        "display_name": "Thread Shape",
        "description": "Snapshot of document inventory and QA history volume.",
        "default_prompt": "Use to choose between broad doc search, scoped search, or memory search. Call once per turn.",
        "mcp_server": "first_party_context",
        "mcp_tool": "get_thread_shape",
        "mcp_enabled": True,
        "contract_version": "1",
    },
}

# Memory-curator operations are first-party MCP contracts as well.  They are
# intentionally grouped under the logical context server while remaining on
# the single physical MCP endpoint.
TOOL_FRIENDLY_CONFIG.update({
    "memory_search": {
        "id": "memory_search", "display_name": "Memory Search",
        "description": "Search visible effective or stored durable memory for the memory curator.",
        "default_prompt": "Search stored memory before proposing changes.", "category": CAT_DURABLE_MEMORY,
        "allowed_caller_nodes": ["memory_manager"], "allowed_node_types": ["memory_manager"],
        "required_node_capabilities": [], "artifact_keys": ["memory_refs"], "warning_codes": [],
        "mcp_server": "first_party_context", "mcp_tool": "memory_search", "mcp_enabled": True, "contract_version": "1",
    },
    "memory_get": {
        "id": "memory_get", "display_name": "Memory Get",
        "description": "Get exact visible durable memory records by ID for the memory curator.",
        "default_prompt": "Read exact memory records before preparing changes.", "category": CAT_DURABLE_MEMORY,
        "allowed_caller_nodes": ["memory_manager"], "allowed_node_types": ["memory_manager"],
        "required_node_capabilities": [], "artifact_keys": ["memory_refs"], "warning_codes": [],
        "mcp_server": "first_party_context", "mcp_tool": "memory_get", "mcp_enabled": True, "contract_version": "1",
    },
    "memory_prepare_change": {
        "id": "memory_prepare_change", "display_name": "Prepare Memory Change",
        "description": "Validate semantic memory intents and prepare one confirmable change set.",
        "default_prompt": "Prepare changes only after reviewing exact memory records.", "category": CAT_DURABLE_MEMORY,
        "allowed_caller_nodes": ["memory_manager"], "allowed_node_types": ["memory_manager"],
        "required_node_capabilities": [], "artifact_keys": ["memory_refs"], "warning_codes": [],
        "mcp_server": "first_party_context", "mcp_tool": "memory_prepare_change", "mcp_enabled": True, "contract_version": "1",
    },
    "internet_search": {
        "id": "internet_search", "display_name": "Curator Internet Search",
        "description": "Search current public internet information for memory curation when approved.",
        "default_prompt": "Use only when current external facts need verification and approval permits it.", "category": CAT_WEB,
        "allowed_caller_nodes": ["memory_manager"], "allowed_node_types": ["memory_manager"],
        "required_node_capabilities": ["web:search"], "artifact_keys": ["web_sources"], "warning_codes": [],
        "mcp_server": "first_party_context", "mcp_tool": "internet_search", "mcp_enabled": True, "contract_version": "1",
    },
})

# Keep the versioned caller-validation registry in sync with the MCP-only
# curator contracts.  These operations are not part of the workflow graph,
# but the MCP boundary still needs a canonical contract ID and metadata.
for _curator_tool_name in ("memory_search", "memory_get", "memory_prepare_change", "internet_search"):
    _friendly = TOOL_FRIENDLY_CONFIG[_curator_tool_name]
    TOOL_CONTRACT_METADATA.setdefault(_curator_tool_name, {
        "id": _friendly["id"],
        "category": _friendly["category"],
        "allowed_caller_nodes": list(_friendly["allowed_caller_nodes"]),
        "allowed_node_types": list(_friendly["allowed_node_types"]),
        "required_node_capabilities": list(_friendly["required_node_capabilities"]),
        "artifact_keys": list(_friendly["artifact_keys"]),
        "warning_codes": list(_friendly["warning_codes"]),
    })

# MCP exposure is mandatory for first-party execution.  Control-plane prompt
# entries such as clarification are not executable MCP tools and remain
# explicitly excluded until they have a concrete handler contract.
for _tool_name, _tool_config in TOOL_FRIENDLY_CONFIG.items():
    _tool_config.setdefault("mcp_server", "first_party_context")
    _tool_config.setdefault("mcp_tool", _tool_name)
    _tool_config.setdefault("contract_version", "1")

for _tool_name in (
    TOOL_NAME_GET_THREAD_SHAPE,
    "search_knowledge",
    "inspect_document",
    "read_context",
    TOOL_NAME_SEARCH_THREAD_CONVERSATION_HISTORY,
    TOOL_NAME_SEARCH_DURABLE_MEMORY,
    TOOL_NAME_SEARCH_THREAD_EVENTS,
    TOOL_NAME_SEARCH_WEB,
    TOOL_NAME_WIKIPEDIA,
    TOOL_NAME_WIKIDATA,
    TOOL_NAME_ARXIV,
    TOOL_NAME_PUB_MED,
    TOOL_NAME_PUBMED,
    TOOL_NAME_SEMANTIC_SCHOLAR_LEGACY,
    TOOL_NAME_SEMANTIC_SCHOLAR,
    TOOL_NAME_STACK_EXCHANGE,
    TOOL_NAME_YAHOO_FINANCE_NEWS,
    TOOL_NAME_PUBLISH_CANVAS,
):
    TOOL_FRIENDLY_CONFIG[_tool_name]["mcp_enabled"] = True

TOOL_FRIENDLY_CONFIG[TOOL_NAME_ASK_FOR_CLARIFICATION]["mcp_enabled"] = False

# Tools used by the memory curator only — not shown in AI Prompt Settings.
INTERNAL_TOOL_NAMES = frozenset({
    "memory_search",
    "memory_get",
    "memory_prepare_change",
    "internet_search",
})

_CATALOG_DEDUPED_TOOL_NAMES = frozenset({
    TOOL_NAME_PUB_MED,
    TOOL_NAME_SEMANTIC_SCHOLAR_LEGACY,
})

BROWSER_TOOL_NAMES = frozenset({
    TOOL_NAME_BROWSER_NAVIGATE,
    TOOL_NAME_BROWSER_SNAPSHOT,
    TOOL_NAME_BROWSER_ACT,
    TOOL_NAME_BROWSER_READ,
    TOOL_NAME_BROWSER_SAVE_TO_THREAD,
})

_CATEGORY_SORT_ORDER = (
    CAT_CONTEXT,
    CAT_RETRIEVAL,
    CAT_THREAD_CONVERSATION_HISTORY,
    CAT_DURABLE_MEMORY,
    CAT_THREAD_EVENTS,
    CAT_WEB,
    CAT_BROWSER,
    CAT_EXTERNAL_RESEARCH,
    CAT_CONTROL,
    CAT_ANSWER,
)

CATEGORY_GROUP_LABELS: Dict[str, str] = {
    CAT_CONTEXT: "Context",
    CAT_RETRIEVAL: "Documents",
    CAT_THREAD_CONVERSATION_HISTORY: "Conversation",
    CAT_DURABLE_MEMORY: "Durable memory",
    CAT_THREAD_EVENTS: "Timeline",
    CAT_WEB: "Web",
    CAT_BROWSER: "Browser workbench",
    CAT_EXTERNAL_RESEARCH: "Research sources",
    CAT_CONTROL: "Control",
    CAT_ANSWER: "Answer",
}

TOOL_INSTRUCTION_KEY_ALIASES: Dict[str, str] = {}
for _alias_tool_name, _alias_cfg in TOOL_FRIENDLY_CONFIG.items():
    if not isinstance(_alias_cfg, dict):
        continue
    _alias_id = str(_alias_cfg.get("id", _alias_tool_name))
    TOOL_INSTRUCTION_KEY_ALIASES[_alias_tool_name] = _alias_id
    TOOL_INSTRUCTION_KEY_ALIASES[_alias_id] = _alias_id


def is_internal_tool(tool_name: str) -> bool:
    return tool_name in INTERNAL_TOOL_NAMES


def is_user_configurable_tool(tool_name: str) -> bool:
    if tool_name in _CATALOG_DEDUPED_TOOL_NAMES or is_internal_tool(tool_name):
        return False
    if tool_name not in TOOL_FRIENDLY_CONFIG or tool_name not in TOOL_CONTRACT_METADATA:
        return False
    allowed_nodes = TOOL_CONTRACT_METADATA[tool_name].get("allowed_caller_nodes") or []
    if allowed_nodes == ["memory_manager"]:
        return False
    return True


def _catalog_sort_key(tool_name: str) -> tuple:
    category = str(TOOL_CONTRACT_METADATA.get(tool_name, {}).get("category", ""))
    try:
        category_index = _CATEGORY_SORT_ORDER.index(category)
    except ValueError:
        category_index = len(_CATEGORY_SORT_ORDER)
    display = str(TOOL_FRIENDLY_CONFIG.get(tool_name, {}).get("display_name", tool_name))
    return (category_index, display.lower(), tool_name)


def iter_user_configurable_tool_names() -> List[str]:
    return sorted(
        (name for name in TOOL_CONTRACT_METADATA if is_user_configurable_tool(name)),
        key=_catalog_sort_key,
    )


def iter_workflow_prompt_tool_names() -> List[str]:
    """Workflow- and chat-facing tools before web/browser gating."""
    return list(iter_user_configurable_tool_names())


def get_workflow_prompt_tool_names(
    *,
    use_web_search: bool = True,
    use_browser_access: bool = False,
) -> List[str]:
    names = iter_workflow_prompt_tool_names()
    if not use_web_search:
        names = [name for name in names if name != TOOL_NAME_SEARCH_WEB]
    if use_browser_access:
        for name in BROWSER_TOOL_NAMES:
            if name not in names:
                names.append(name)
    else:
        names = [name for name in names if name not in BROWSER_TOOL_NAMES]
    return names


def tool_names_for_contract_id(contract_id: str) -> List[str]:
    return sorted(
        name
        for name, metadata in TOOL_CONTRACT_METADATA.items()
        if isinstance(metadata, dict) and metadata.get("id") == contract_id
    )


# Builtin workflow specs and Hermes exports may use MCP ids that differ from registry keys.
WORKFLOW_TOOL_IDENTIFIER_ALIASES: Dict[str, str] = {
    "pub_med": "pubmed",
    "semanticscholar": "semantic_scholar",
    "publish_canvas": "research_canvas",
}


def normalize_workflow_tool_identifier(identifier: str) -> str:
    step = WORKFLOW_TOOL_IDENTIFIER_ALIASES.get(identifier, identifier)
    return TOOL_INSTRUCTION_KEY_ALIASES.get(step, step)


def is_accounted_callable_tool_identifier(identifier: str) -> bool:
    """True when a workflow allowed_tool id maps to catalog, internal, or contract tools."""
    name = normalize_workflow_tool_identifier(identifier)
    if is_internal_tool(name) or is_user_configurable_tool(name):
        return True
    contracted = tool_names_for_contract_id(name)
    if contracted:
        return any(
            is_user_configurable_tool(tool_name) or is_internal_tool(tool_name)
            for tool_name in contracted
        )
    catalog_names = {entry["tool_name"] for entry in get_settings_tool_catalog_entries()}
    return name in catalog_names


def build_tool_catalog_entry(tool_name: str) -> Dict[str, str]:
    cfg = TOOL_FRIENDLY_CONFIG.get(tool_name, {})
    contract = TOOL_CONTRACT_METADATA.get(tool_name, {})
    alias_id = str(cfg.get("id", tool_name))
    category = str(contract.get("category", "") or "")
    return {
        "tool_name": tool_name,
        "id": alias_id,
        "display_name": str(cfg.get("display_name", alias_id.replace("_", " ").title())),
        "description": str(cfg.get("description", "")),
        "default_prompt": str(
            cfg.get("default_prompt", "Use this tool when it is the most relevant retrieval path.")
        ),
        "category": category,
        "group_label": CATEGORY_GROUP_LABELS.get(category, category.replace("_", " ").title()),
    }


def get_settings_tool_catalog_entries() -> List[Dict[str, str]]:
    return [build_tool_catalog_entry(name) for name in iter_user_configurable_tool_names()]


def apply_tool_instruction_key_aliases(raw: Dict[str, str]) -> Dict[str, str]:
    merged = dict(raw)
    for key, value in list(raw.items()):
        canonical = TOOL_INSTRUCTION_KEY_ALIASES.get(key)
        if canonical and canonical not in merged:
            merged[canonical] = value
    return merged


def format_model_tool_inventory_section(catalog_entries: List[Dict[str, str]]) -> str:
    lines = [
        "## Tool Inventory",
        "",
        "These are the retrieval and clarification tools available in this runtime:",
    ]
    current_group = ""
    for item in catalog_entries:
        group = str(item.get("group_label") or "")
        if group and group != current_group:
            current_group = group
            lines.extend(["", f"### {group}", ""])
        lines.append(
            f"- {item['display_name']} (tool name: `{item['tool_name']}`): {item['description']}"
        )
    return "\n".join(lines).strip()
