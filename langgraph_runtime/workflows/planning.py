from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from runtime_protocol.errors import RuntimeError as AgentRuntimeError
from langgraph_runtime.workflows.enums import PlannerRiskLevel, PlannerRoute, PLANNER_ROUTES, ToolContractId, WorkflowNodeType
from runtime_protocol.trace import compact_preview
from langgraph_runtime.workflows.external_research import (
    BROWSER_TOOL_CONTRACT_IDS,
    web_worker_enabled_flags,
)


WORKER_NODE_ORDER = [
    WorkflowNodeType.RETRIEVAL_WORKER.value,
    WorkflowNodeType.THREAD_CONVERSATION_HISTORY_WORKER.value,
    WorkflowNodeType.DURABLE_MEMORY_WORKER.value,
    WorkflowNodeType.THREAD_EVENTS_WORKER.value,
    WorkflowNodeType.WEB_WORKER.value,
]

WORKER_NODE_TYPES = set(WORKER_NODE_ORDER)


TEMPORAL_PLAN_RE = re.compile(
    r"\b("
    r"latest|most\s+recent|recent|newest|current|first|earliest|oldest|last|"
    r"since|before|after|earlier|later|timeline|chronolog(?:y|ical)|sequence|order|"
    r"when|date|time"
    r")\b",
    re.IGNORECASE,
)

MEMORY_PLAN_RE = re.compile(
    r"\b("
    r"previously|prior|earlier\s+(answer|conversation|chat|discussion)|"
    r"remember|discussed|talked\s+about|said\s+before|you\s+said|we\s+(said|discussed|talked)"
    r")\b",
    re.IGNORECASE,
)

LONG_TERM_MEMORY_PLAN_RE = re.compile(
    r"\b("
    r"remembered|memory|preference|profile|project\s+(memory|context|fact)|"
    r"what\s+(do|did)\s+you\s+know\s+about\s+me|saved\s+(memory|context)"
    r")\b",
    re.IGNORECASE,
)

DOCUMENT_PLAN_RE = re.compile(
    r"\b("
    r"document|pdf|paper|uploaded|upload|file|source|page|section|chapter|"
    r"quote|cite|citation|excerpt|summar(?:y|ize)|abstract"
    r")\b",
    re.IGNORECASE,
)

META_CLARIFICATION_RE = re.compile(
    r"^(?:"
    r"(?:did|do|does|are|were|can|could|would|should)\s+you\s+(?:mean|want|intend|refer|ask)"
    r"|(?:do|did|would|should)\s+i\s+(?:mean|want|intend|refer|ask)"
    r"|(?:is|was)\s+your\s+(?:question|intent|request)"
    r"|(?:is|was|does|did)\s+(?:the\s+)?user\b"
    r")",
    re.IGNORECASE,
)


def infer_required_plan_steps(question: Optional[str]) -> List[str]:
    """Return worker nodes that should be present for obvious query intent cues."""

    text = str(question or "")
    required: List[str] = []
    if TEMPORAL_PLAN_RE.search(text):
        required.append(WorkflowNodeType.THREAD_EVENTS_WORKER.value)
    if (
        MEMORY_PLAN_RE.search(text)
        and WorkflowNodeType.THREAD_CONVERSATION_HISTORY_WORKER.value not in required
        and WorkflowNodeType.THREAD_EVENTS_WORKER.value not in required
    ):
        required.append(WorkflowNodeType.THREAD_CONVERSATION_HISTORY_WORKER.value)
    if LONG_TERM_MEMORY_PLAN_RE.search(text) and WorkflowNodeType.DURABLE_MEMORY_WORKER.value not in required:
        required.append(WorkflowNodeType.DURABLE_MEMORY_WORKER.value)
    if DOCUMENT_PLAN_RE.search(text) and WorkflowNodeType.RETRIEVAL_WORKER.value not in required:
        required.append(WorkflowNodeType.RETRIEVAL_WORKER.value)
    return required


def worker_nodes_from_spec(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    config = spec.get("config") if isinstance(spec.get("config"), dict) else {}
    graph = config.get("graph") if isinstance(config.get("graph"), dict) else {}
    nodes = graph.get("nodes") if isinstance(graph.get("nodes"), list) else []
    workers: List[Dict[str, Any]] = []
    for node in nodes:
        if not isinstance(node, dict):
            continue
        node_id = node.get("id")
        node_type = node.get("type")
        if not isinstance(node_id, str) or not isinstance(node_type, str) or node_type not in WORKER_NODE_TYPES:
            continue
        workers.append({
            "id": node_id,
            "type": node_type,
            "label": str(node.get("label") or node_id),
            "tool_contract_ids": [str(item) for item in node.get("tool_contract_ids") or [] if isinstance(item, str)],
        })
    return workers


def _default_worker_nodes() -> List[Dict[str, Any]]:
    return [{"id": node_type, "type": node_type, "label": node_type, "tool_contract_ids": []} for node_type in WORKER_NODE_ORDER]


def _worker_nodes_by_type(worker_nodes: Any) -> Dict[str, List[Dict[str, Any]]]:
    available = _default_worker_nodes() if worker_nodes is None else worker_nodes if isinstance(worker_nodes, list) else []
    by_type: Dict[str, List[Dict[str, Any]]] = {node_type: [] for node_type in WORKER_NODE_ORDER}
    for node in available:
        if not isinstance(node, dict):
            continue
        node_id = node.get("id")
        node_type = node.get("type")
        if isinstance(node_id, str) and node_id and isinstance(node_type, str) and node_type in WORKER_NODE_TYPES:
            by_type.setdefault(node_type, []).append(node)
    return by_type


def available_worker_node_ids(worker_nodes: Any) -> List[str]:
    by_type = _worker_nodes_by_type(worker_nodes)
    ids: List[str] = []
    for node_type in WORKER_NODE_ORDER:
        ids.extend(str(node["id"]) for node in by_type.get(node_type, []))
    return ids


def worker_decision_contract_errors(
    parsed: Dict[str, Any],
    *,
    worker_nodes: Any,
    use_web_search: bool,
    use_browser_access: bool = False,
    require_route: bool = True,
) -> List[str]:
    """Validate exhaustive typed worker selection without making semantic choices."""

    available = available_worker_node_ids(worker_nodes)
    decisions = parsed.get("worker_decisions")
    errors: List[str] = []
    if require_route and parsed.get("route") not in PLANNER_ROUTES:
        errors.append("route must be one of execute, direct, or clarify")
    if not isinstance(decisions, list):
        return [*errors, "worker_decisions must be an array containing one decision for every available worker"]

    seen: set[str] = set()
    selected = 0
    by_type = _worker_nodes_by_type(worker_nodes)
    web_ids = {str(node["id"]) for node in by_type.get(WorkflowNodeType.WEB_WORKER.value, [])}
    allow_web_worker = web_worker_enabled_flags(
        use_web_search=use_web_search,
        use_browser_access=use_browser_access,
    )
    for index, decision in enumerate(decisions):
        if not isinstance(decision, dict):
            errors.append(f"worker_decisions[{index}] must be an object")
            continue
        worker_id = decision.get("worker_node_id")
        if not isinstance(worker_id, str):
            errors.append(f"worker_decisions[{index}].worker_node_id must be a string")
            continue
        if worker_id != worker_id.strip():
            errors.append(f"worker_decisions[{index}].worker_node_id must not contain leading or trailing whitespace")
            continue
        if worker_id not in available:
            errors.append(f"worker_decisions[{index}].worker_node_id must be an exact available worker id")
            continue
        if worker_id in seen:
            errors.append(f"worker_decisions contains duplicate worker id {worker_id}")
        seen.add(worker_id)
        if not isinstance(decision.get("selected"), bool):
            errors.append(f"worker decision for {worker_id} must contain boolean selected")
            continue
        if decision["selected"]:
            selected += 1
            if not str(decision.get("query") or "").strip():
                errors.append(f"selected worker {worker_id} must contain a non-empty query")
            if worker_id in web_ids and not allow_web_worker:
                errors.append(f"worker {worker_id} cannot be selected while web search and browser access are disabled")
        if not str(decision.get("reason") or "").strip():
            errors.append(f"worker decision for {worker_id} must contain a reason")

    missing = [worker_id for worker_id in available if worker_id not in seen]
    if missing:
        errors.append("worker_decisions is missing: " + ", ".join(missing))
    route = parsed.get("route")
    if require_route and route == PlannerRoute.EXECUTE.value and selected == 0:
        errors.append("execute route must select at least one worker")
    if require_route and route in {PlannerRoute.DIRECT.value, PlannerRoute.CLARIFY.value} and selected:
        errors.append(f"{route} route must not select workers")
    return errors


def selected_worker_decisions(parsed: Dict[str, Any], *, worker_nodes: Any) -> List[Dict[str, Any]]:
    decisions = parsed.get("worker_decisions")
    if not isinstance(decisions, list):
        return []
    available = set(available_worker_node_ids(worker_nodes))
    selected: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for decision in decisions:
        if not isinstance(decision, dict) or decision.get("selected") is not True:
            continue
        worker_id = decision.get("worker_node_id")
        if not isinstance(worker_id, str) or worker_id not in available or worker_id in seen:
            continue
        seen.add(worker_id)
        selected.append(decision)
    return selected


def _resolve_worker_reference(value: Any, *, by_id: Dict[str, Dict[str, Any]], by_type: Dict[str, List[Dict[str, Any]]]) -> Optional[str]:
    del by_type
    if isinstance(value, dict):
        return None
    if not isinstance(value, str) or not value:
        return None
    if value != value.strip():
        return None
    if value in by_id:
        return value
    return None


def ordered_plan_steps(steps: List[str], worker_nodes: Any = None) -> List[str]:
    del worker_nodes
    return list(steps)


def normalize_clarification_options(value: Any, *, limit: int = 4, chars: int = 240) -> List[str]:
    """Return distinct, bounded questions that are not meta-framed clarification prompts."""

    normalized: List[str] = []
    seen: set[str] = set()
    for text in bounded_string_list(value, limit=limit, chars=chars):
        candidate = text.strip()
        key = candidate.casefold()
        if not candidate or key in seen or META_CLARIFICATION_RE.match(candidate):
            continue
        seen.add(key)
        normalized.append(candidate)
    return normalized


def clarification_contract_errors(parsed: Dict[str, Any]) -> List[str]:
    """Validate clarification output before the bounded repair attempt."""
    if parsed.get("route") != PlannerRoute.CLARIFY.value:
        return []
    if len(normalize_clarification_options(parsed.get("clarification_options"))) < 2:
        return ["clarification_options must contain at least two distinct questions when route is clarify"]
    return []


def execution_plan_contract_errors(
    parsed: Dict[str, Any],
    *,
    use_web_search: bool,
    use_browser_access: bool = False,
    worker_nodes: Any = None,
    bypass_clarification: bool = False,
) -> List[str]:
    """Reject legacy aliases and missing execute plans before normalization."""

    errors: List[str] = []
    route = parsed.get("route")
    if route not in PLANNER_ROUTES:
        errors.append("route must be one of execute, direct, or clarify")
        return errors
    if route == PlannerRoute.CLARIFY.value and bypass_clarification:
        errors.append("route clarify is not allowed when clarification is disabled")
    if "worker_decisions" in parsed and not isinstance(parsed.get("worker_decisions"), list):
        errors.append("worker_decisions must be an array")
        return errors
    if isinstance(parsed.get("worker_decisions"), list):
        errors.extend(
            worker_decision_contract_errors(
                parsed,
                worker_nodes=worker_nodes,
                use_web_search=use_web_search,
                use_browser_access=use_browser_access,
                require_route=False,
            )
        )
        if route == PlannerRoute.EXECUTE.value and not any(
            isinstance(item, dict) and item.get("selected") is True for item in (parsed.get("worker_decisions") or [])
        ):
            errors.append("execute route must select at least one worker")
        if route in {PlannerRoute.DIRECT.value, PlannerRoute.CLARIFY.value} and any(
            isinstance(item, dict) and item.get("selected") is True for item in (parsed.get("worker_decisions") or [])
        ):
            errors.append(f"{route} route must not select workers")
        return errors
    if "steps" in parsed and "execution_plan" not in parsed:
        errors.append("use execution_plan instead of the legacy steps field")
    if route == PlannerRoute.EXECUTE.value:
        raw_steps = parsed.get("execution_plan")
        if not isinstance(raw_steps, list) or not raw_steps:
            errors.append("execute route requires a non-empty execution_plan array")
        else:
            by_type = _worker_nodes_by_type(worker_nodes)
            by_id = {str(node["id"]): node for nodes in by_type.values() for node in nodes}
            web_node_ids = {str(node["id"]) for node in by_type.get(WorkflowNodeType.WEB_WORKER.value, [])}
            allow_web_worker = web_worker_enabled_flags(
                use_web_search=use_web_search,
                use_browser_access=use_browser_access,
            )
            resolved: List[str] = []
            for step in raw_steps:
                if isinstance(step, dict):
                    errors.append("execution_plan entries must be worker node id strings, not objects")
                    continue
                if not isinstance(step, str):
                    errors.append(f"execution_plan entry {step!r} must be a string")
                    continue
                if step != step.strip():
                    errors.append("execution_plan entries must not contain leading or trailing whitespace")
                    continue
                node_id = _resolve_worker_reference(step, by_id=by_id, by_type=by_type)
                if not node_id:
                    errors.append(f"execution_plan entry {step!r} is not a known worker id")
                    continue
                if node_id in resolved:
                    errors.append(f"execution_plan contains duplicate worker id {node_id}")
                    continue
                resolved.append(node_id)
            if allow_web_worker is False and any(step in web_node_ids for step in resolved):
                errors.append("execution_plan must not include web workers when web search and browser access are disabled")
            catalog_order = [
                node_id for node_id in available_worker_node_ids(worker_nodes) if node_id in set(resolved)
            ]
            if resolved != catalog_order:
                errors.append("execution_plan must list worker node ids in catalog order without reordering")
    return errors


def normalize_execution_plan(
    parsed: Dict[str, Any],
    *,
    use_web_search: bool,
    use_browser_access: bool = False,
    question: Optional[str] = None,
    bypass_clarification: bool = False,
    worker_nodes: Any = None,
) -> Dict[str, Any]:
    del question, use_web_search, use_browser_access
    # Contract errors run before this; normalization must not invent routes or steps.
    route = str(parsed.get("route"))
    has_worker_decisions = isinstance(parsed.get("worker_decisions"), list)
    selected_decisions = selected_worker_decisions(parsed, worker_nodes=worker_nodes)
    raw_steps = (
        [decision.get("worker_node_id") for decision in selected_decisions]
        if has_worker_decisions
        else list(parsed.get("execution_plan") or [])
    )
    steps: List[str] = []
    by_type = _worker_nodes_by_type(worker_nodes)
    by_id = {str(node["id"]): node for nodes in by_type.values() for node in nodes}
    for step in raw_steps:
        if has_worker_decisions:
            node_id = step if isinstance(step, str) else None
        else:
            node_id = _resolve_worker_reference(step, by_id=by_id, by_type=by_type)
        if isinstance(node_id, str) and node_id and node_id not in steps:
            steps.append(node_id)
    steps = ordered_plan_steps(steps, worker_nodes)
    if route != PlannerRoute.EXECUTE.value:
        steps = []
    clarification_options = parsed.get("clarification_options")
    if route == PlannerRoute.CLARIFY.value:
        clarification_options = normalize_clarification_options(clarification_options)
        if len(clarification_options) < 2:
            raise AgentRuntimeError(
                "planner_output_invalid",
                "The planner returned insufficient clarification choices",
                retryable=True,
                details={"field": "clarification_options", "minimum": 2},
            )
    return {
        "route": route,
        "route_reason": str(parsed.get("reason") or parsed.get("route_reason") or ""),
        "execution_plan": steps,
        "clarification_options": clarification_options if route == PlannerRoute.CLARIFY.value else None,
        "normalization_notes": [],
    }


def risk_level(value: Any) -> str:
    text = str(value or "").strip().lower()
    allowed = {level.value for level in PlannerRiskLevel}
    if text not in allowed:
        raise ValueError(f"risk level must be one of {sorted(allowed)}")
    return text


def bounded_string_list(value: Any, *, limit: int = 5, chars: int = 240) -> List[str]:
    if not isinstance(value, list):
        return []
    result: List[str] = []
    for item in value[:limit]:
        if isinstance(item, dict):
            item = item.get("text") or item.get("label") or item.get("title") or item.get("question")
        if item is None:
            continue
        text = compact_preview(str(item), limit=chars)
        if text:
            result.append(text)
    return result


def bounded_confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def replan_budget(state: Dict[str, Any]) -> int:
    try:
        return max(1, int(state.get("replans", 1)))
    except (TypeError, ValueError):
        return 1


def current_replan_count(state: Dict[str, Any]) -> int:
    try:
        return max(0, int(state.get("replan_count", 0)))
    except (TypeError, ValueError):
        return 0


def evaluator_report_contract_errors(parsed: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if not isinstance(parsed.get("sufficient"), bool):
        errors.append("sufficient must be a boolean")
    confidence = parsed.get("confidence")
    if not isinstance(confidence, (int, float)):
        errors.append("confidence must be a number from 0 to 1")
    elif not 0 <= float(confidence) <= 1:
        errors.append("confidence must be between 0 and 1")
    for field in ("missing_evidence", "recommended_next_steps"):
        value = parsed.get(field)
        if not isinstance(value, list):
            errors.append(f"{field} must be an array of strings with at most 5 items")
        elif len(value) > 5:
            errors.append(f"{field} must have at most 5 items")
        elif any(not isinstance(item, str) for item in value):
            errors.append(f"{field} items must be strings")
    for field in ("citation_risk", "contradiction_risk"):
        if parsed.get(field) not in {
            PlannerRiskLevel.LOW.value,
            PlannerRiskLevel.MEDIUM.value,
            PlannerRiskLevel.HIGH.value,
        }:
            errors.append(f"{field} must be one of low, medium, or high")
    if not isinstance(parsed.get("reason"), str):
        errors.append("reason must be a string")
    return errors


def normalize_evaluator_report(parsed: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    del state
    sufficient = parsed.get("sufficient")
    if not isinstance(sufficient, bool):
        raise ValueError("sufficient must be a boolean")
    confidence = bounded_confidence(parsed.get("confidence"))
    missing_evidence = bounded_string_list(parsed.get("missing_evidence"))
    recommended_next_steps = bounded_string_list(parsed.get("recommended_next_steps"))
    return {
        "sufficient": sufficient,
        "confidence": confidence,
        "missing_evidence": missing_evidence,
        "citation_risk": risk_level(parsed.get("citation_risk")),
        "contradiction_risk": risk_level(parsed.get("contradiction_risk")),
        "recommended_next_steps": recommended_next_steps,
        "reason": compact_preview(str(parsed.get("reason") or ""), limit=500),
    }


def replanner_execution_plan_contract_errors(
    parsed: Dict[str, Any],
    *,
    use_web_search: bool,
    use_browser_access: bool = False,
    allowed_tool_ids: Any,
    worker_nodes: Any = None,
) -> List[str]:
    errors: List[str] = []
    if "steps" in parsed and "execution_plan" not in parsed and "worker_decisions" not in parsed:
        errors.append("use execution_plan or worker_decisions instead of the legacy steps field")
    if not str(parsed.get("reason") or "").strip():
        errors.append("reason must be a non-empty string")
    return errors + execution_plan_contract_errors(
        parsed,
        use_web_search=use_web_search,
        use_browser_access=use_browser_access,
        worker_nodes=worker_nodes,
    )


def normalize_replanner_execution_plan(
    parsed: Dict[str, Any],
    *,
    use_web_search: bool,
    use_browser_access: bool = False,
    allowed_tool_ids: Any,
    worker_nodes: Any = None,
) -> Dict[str, Any]:
    del allowed_tool_ids
    selected_decisions = selected_worker_decisions(parsed, worker_nodes=worker_nodes)
    raw_steps = (
        [decision.get("worker_node_id") for decision in selected_decisions]
        if isinstance(parsed.get("worker_decisions"), list)
        else list(parsed.get("execution_plan") or [])
    )
    steps: List[str] = []
    by_type = _worker_nodes_by_type(worker_nodes)
    by_id = {str(node["id"]): node for nodes in by_type.values() for node in nodes}
    if isinstance(raw_steps, list):
        for step in raw_steps:
            node_id = _resolve_worker_reference(step, by_id=by_id, by_type=by_type)
            if node_id and node_id not in steps:
                steps.append(node_id)
    return {
        "execution_plan": ordered_plan_steps(steps, worker_nodes),
        "reason": str(parsed.get("reason") or ""),
        "normalization_notes": [],
    }

