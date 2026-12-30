from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from langgraph_runtime.agent.reasoning import normalize_ai_response
from langgraph_runtime.workflows.enums import NodeEventStatus
from langgraph_runtime.workflows.model_output_loop import invoke_with_model_output_validation


@dataclass(frozen=True)
class JsonDecisionNodeSpec:
    node_name: str
    prompt_section: str
    system_message: str
    prompt: str
    failure_data: Dict[str, Any]


def parse_json_decision(response: Any) -> Dict[str, Any]:
    """Parse a JSON object from visible answer text only (no reasoning-channel fallback)."""
    normalized = normalize_ai_response(response)
    raw = str(normalized.get("answer") or "").strip()
    if not raw:
        raise ValueError("model answer is empty")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("model answer must be a JSON object")
    return parsed


def build_decision_node_event_data(
    *,
    leading_fields: Dict[str, Any],
    input_refs: Dict[str, Any],
    input_preview: Dict[str, Any],
    prompt_summary: Dict[str, Any],
    llm_result_summary: Dict[str, Any],
    output_refs: Dict[str, Any],
    output_preview: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    data = {
        "status": NodeEventStatus.COMPLETED.value,
        **leading_fields,
        "input_refs": input_refs,
        "input_preview": input_preview,
        "prompt_summary": prompt_summary,
        "llm_result_summary": llm_result_summary,
        "output_refs": output_refs,
    }
    if output_preview is not None:
        data["output_preview"] = output_preview
    return data


async def invoke_json_decision_node(
    state: Dict[str, Any],
    config: RunnableConfig,
    *,
    started: float,
    spec: JsonDecisionNodeSpec,
    llm: Any,
    llm_retry_observer: Callable[[], Tuple[List[Dict[str, Any]], Callable[[Dict[str, Any]], None]]],
    prompt_summary: Callable[[str, str, str], Dict[str, Any]],
    invoke_llm_for_node: Callable[..., Awaitable[Any]],
    safe_json_object: Callable[[str], Dict[str, Any]],
) -> tuple[Any, Dict[str, Any], Dict[str, Any], List[Dict[str, Any]]]:
    del safe_json_object
    retry_attempts, retry_observer = llm_retry_observer()
    prompt_details = prompt_summary(spec.prompt_section, spec.system_message, spec.prompt)
    response = await invoke_llm_for_node(
        llm.ainvoke,
        [
            SystemMessage(content=spec.system_message),
            HumanMessage(content=spec.prompt),
        ],
        state=state,
        config=config,
        node=spec.node_name,
        started=started,
        retry_observer=retry_observer,
        retry_attempts=retry_attempts,
        model_name=state.get("llm_model"),
        failure_data={**spec.failure_data, "prompt_summary": prompt_details},
    )
    parsed = parse_json_decision(response)
    return response, parsed, prompt_details, retry_attempts


async def invoke_validated_json_decision_node(
    state: Dict[str, Any],
    config: RunnableConfig,
    *,
    started: float,
    spec: JsonDecisionNodeSpec,
    validate: Callable[[Dict[str, Any]], List[str]],
    review_when: Optional[Callable[[Dict[str, Any]], bool]] = None,
    llm: Any,
    llm_retry_observer: Callable[[], Tuple[List[Dict[str, Any]], Callable[[Dict[str, Any]], None]]],
    prompt_summary: Callable[[str, str, str], Dict[str, Any]],
    invoke_llm_for_node: Callable[..., Awaitable[Any]],
    safe_json_object: Callable[[str], Dict[str, Any]],
) -> tuple[Any, Dict[str, Any], Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    del safe_json_object, llm_retry_observer
    prompt_details = prompt_summary(spec.prompt_section, spec.system_message, spec.prompt)
    base_messages = [
        SystemMessage(content=spec.system_message),
        HumanMessage(content=spec.prompt),
    ]

    def _validate(parsed: Dict[str, Any]) -> List[str]:
        errors = list(validate(parsed))
        if not errors and review_when is not None and review_when(parsed):
            errors.append(
                "coverage_review: selected workers must cover every explicit source, scope, and evidence requirement"
            )
        return errors

    parsed, response, retry_attempts, trace = await invoke_with_model_output_validation(
        state=state,
        config=config,
        node=spec.node_name,
        started=started,
        messages=base_messages,
        invoke=llm.ainvoke,
        parse=parse_json_decision,
        validate=_validate,
        model_name=state.get("llm_model"),
        failure_data={**spec.failure_data, "prompt_summary": prompt_details},
    )
    repair_data = {
        "attempted": True,
        "mode": "model_output_validation_retry",
        "initial_errors": [],
        "remaining_errors": [],
        "model_output_retry": trace.to_dict(),
    }
    return response, parsed, prompt_details, retry_attempts, repair_data