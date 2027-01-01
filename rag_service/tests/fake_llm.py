"""Deterministic OpenAI-compatible provider for external runtime CI."""

import asyncio
import json

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()


def _message_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content or "")

_BUILTIN_WORKER_IDS = (
    "retrieval_worker",
    "thread_conversation_history_worker",
    "durable_memory_worker",
    "thread_events_worker",
    "web_worker",
)


def _skipped_worker_decisions() -> list[dict]:
    return [
        {
            "worker_node_id": worker_id,
            "selected": False,
            "query": None,
            "reason": "Deterministic smoke: worker not selected.",
        }
        for worker_id in _BUILTIN_WORKER_IDS
    ]


def _planner_direct_json() -> str:
    return json.dumps(
        {
            "route": "direct",
            "reason": "Deterministic planner direct route for external runtime smoke.",
            "worker_decisions": _skipped_worker_decisions(),
        }
    )


def _evidence_evaluator_json() -> str:
    return json.dumps(
        {
            "sufficient": True,
            "confidence": 0.9,
            "missing_evidence": [],
            "citation_risk": "low",
            "contradiction_risk": "low",
            "recommended_next_steps": [],
            "reason": "Deterministic evidence evaluation for external runtime smoke.",
        }
    )


def _replanner_json() -> str:
    decisions = [
        {
            "worker_node_id": "retrieval_worker",
            "selected": True,
            "query": "Summarize the available evidence.",
            "reason": "Retrieve document evidence for smoke replan.",
        }
    ]
    for worker_id in _BUILTIN_WORKER_IDS:
        if worker_id == "retrieval_worker":
            continue
        decisions.append(
            {
                "worker_node_id": worker_id,
                "selected": False,
                "query": None,
                "reason": "Deterministic smoke: worker not selected.",
            }
        )
    return json.dumps(
        {
            "reason": "Deterministic replan for external runtime smoke.",
            "worker_decisions": decisions,
        }
    )


@app.get("/v1/models")
async def models():
    return {
        "object": "list",
        "data": [
            {"id": "external_runtime-deterministic", "object": "model"},
            {"id": "external_runtime-deterministic-embedding", "object": "model"},
            {"id": "hermes-runtime-deterministic-hermes", "object": "model"},
        ],
    }


@app.post("/v1/embeddings")
async def embeddings(payload: dict):
    values = payload.get("input")
    inputs = values if isinstance(values, list) else [values]
    data = []
    for index, value in enumerate(inputs):
        text = str(value or "")
        # Stable, non-zero vectors keep the boundary test deterministic without
        # downloading or initializing a Hugging Face embedding model.
        checksum = sum(text.encode("utf-8")) or 1
        vector = [((checksum + offset * 17) % 101 + 1) / 101 for offset in range(8)]
        data.append({"object": "embedding", "index": index, "embedding": vector})
    return {
        "object": "list",
        "model": payload.get("model") or "external_runtime-deterministic-embedding",
        "data": data,
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }


@app.post("/v1/chat/completions")
async def completions(payload: dict):
    messages = payload.get("messages") or []
    question = next(
        (_message_text(item.get("content")) for item in reversed(messages) if item.get("role") == "user"),
        "",
    )
    prompt = "\n".join(_message_text(item.get("content")) for item in messages).lower()
    content = "Deterministic evidence summary: the fake provider confirms the requested document evidence."
    if "strict router for a rag workflow" in prompt:
        content = '{"route":"direct","reason":"Deterministic boundary smoke route."}'
    elif "strict planner for a scoped rag workflow" in prompt:
        content = _planner_direct_json()
    elif "strict evidence evaluator for a bounded rag workflow" in prompt:
        content = _evidence_evaluator_json()
    elif "strict replanner for a bounded rag workflow" in prompt:
        content = _replanner_json()
    elif "strict answer-quality evaluator" in prompt:
        content = '{"pass":true,"reason":"Deterministic answer accepted.","issues":[]}'
    elif "clarif" in question.lower():
        content = "Deterministic clarification response."
    response = {
        "id": "external_runtime-deterministic-response",
        "object": "chat.completion",
        "model": payload.get("model") or "external_runtime-deterministic",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    if payload.get("tool_choice") == "required" and payload.get("tools"):
        function = payload["tools"][0].get("function") or {}
        response["choices"][0]["message"] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "external-runtime-tool-probe",
                "type": "function",
                "function": {"name": function.get("name"), "arguments": "{}"},
            }],
        }
        response["choices"][0]["finish_reason"] = "tool_calls"
    if not payload.get("stream"):
        return response

    async def chunks():
        words = content.split(" ")
        slow = "continue until stopped" in question.lower()
        for index, word in enumerate(words):
            chunk = {
                "id": response["id"],
                "object": "chat.completion.chunk",
                "model": response["model"],
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": (("" if index == 0 else " ") + word)},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            if slow:
                await asyncio.sleep(1)
        final = {
            "id": response["id"],
            "object": "chat.completion.chunk",
            "model": response["model"],
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n"

    return StreamingResponse(chunks(), media_type="text/event-stream")

