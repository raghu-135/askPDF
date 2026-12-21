import os
from dotenv import load_dotenv
load_dotenv()
import httpx
import asyncio
import logging
import math
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Mapping, Optional, Sequence
from fastapi import HTTPException
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from openai import BaseModel as OpenAIBaseModel

from app.product_orchestration.workflow_runtime import default_agent_workflow_key
from app.prompts.defaults import DEFAULT_SYSTEM_ROLE
from app.services.memory_policy import (
    DEFAULT_THREAD_MEMORY_SETTINGS,
    normalize_thread_memory_settings,
)
from app.services.canvas_format_settings import default_canvas_format
from app.services.embedding_model_catalog import embedding_configs_for_ids
from runtime_protocol.llm_provider import llm_provider_configuration, openai_sdk_default_headers

try:
    from sentence_transformers import SentenceTransformer, CrossEncoder
except Exception:
    SentenceTransformer = None
    CrossEncoder = None

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _managed_http_client(name: str):
    """Expose an application client without transferring close ownership."""
    from app.http_clients import get_http_client

    yield get_http_client(name)


def llm_provider_auth() -> tuple[str, Dict[str, str]]:
    """Return the shared LLM server SDK key and request headers."""
    provider = llm_provider_configuration()
    return provider.sdk_api_key, dict(provider.request_headers)

_REASONING_RESPONSE_FIELDS = (
    "reasoning",
    "reasoning_content",
    "reasoning_details",
    "reasoning_summary",
    "reasoning_text",
    "thinking",
    "thoughts",
)


class ReasoningChatOpenAI(ChatOpenAI):
    """ChatOpenAI variant that preserves OpenAI-compatible reasoning extensions."""

    def _create_chat_result(self, response, generation_info=None):
        result = super()._create_chat_result(response, generation_info)
        response_dict = (
            response
            if isinstance(response, dict)
            else response.model_dump(
                exclude={"choices": {"__all__": {"message": {"parsed"}}}}
            )
            if isinstance(response, OpenAIBaseModel)
            else {}
        )

        choices = response_dict.get("choices", []) if isinstance(response_dict, dict) else []
        for generation, choice in zip(result.generations, choices):
            message_dict = choice.get("message", {}) if isinstance(choice, dict) else {}
            if not isinstance(message_dict, dict):
                continue
            preserved = {
                key: value
                for key, value in message_dict.items()
                if key in _REASONING_RESPONSE_FIELDS and value
            }
            if preserved:
                generation.message.additional_kwargs.update(preserved)

        return result

# Process-lifetime probe results. Live completions run only on a miss.
_model_ready_cache: Dict[str, bool] = {}
_model_ready_locks: Dict[str, asyncio.Lock] = {}


def _check_model_ready_cache(cache_key: str) -> bool | None:
    """Return a cached probe result, or None when that id has never been probed."""
    if cache_key not in _model_ready_cache:
        return None
    return _model_ready_cache[cache_key]


def _update_model_ready_cache(cache_key: str, is_ready: bool) -> bool:
    """Store a probe result until process restart and return it."""
    _model_ready_cache[cache_key] = is_ready
    return is_ready


def _lock_for_model_probe(cache_key: str) -> asyncio.Lock:
    lock = _model_ready_locks.get(cache_key)
    if lock is None:
        lock = asyncio.Lock()
        _model_ready_locks[cache_key] = lock
    return lock


# Token budget configuration
def get_default_token_budget():
    budget = os.getenv("DEFAULT_TOKEN_BUDGET")
    if budget is None:
        raise ValueError("DEFAULT_TOKEN_BUDGET environment variable is not set")
    return int(budget)

def get_replans_limit():
    val = os.getenv("REPLANS_LIMIT")
    if val is None:
        raise ValueError("REPLANS_LIMIT environment variable is not set")
    limit = int(val)
    if limit < 1:
        raise ValueError("REPLANS_LIMIT must be at least 1")
    return limit

DEFAULT_TOKEN_BUDGET = get_default_token_budget()
REPLANS_LIMIT = get_replans_limit()

def get_env_int(name: str, default: int | None = None) -> int:
    val = os.getenv(name)
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"{name} environment variable is not set")
    return int(val)

MAX_CUSTOM_INSTRUCTIONS_CHARS = get_env_int("MAX_CUSTOM_INSTRUCTIONS_CHARS")
MAX_SYSTEM_ROLE_CHARS = get_env_int("MAX_SYSTEM_ROLE_CHARS")
MAX_TOOL_INSTRUCTION_CHARS = get_env_int("MAX_TOOL_INSTRUCTION_CHARS")

MAX_ITERATIONS_SUFFICIENT_COVERAGE = get_env_int("MAX_ITERATIONS_SUFFICIENT_COVERAGE")
MAX_ITERATIONS_PROBABLY_SUFFICIENT_COVERAGE = get_env_int("MAX_ITERATIONS_PROBABLY_SUFFICIENT_COVERAGE")
WEB_SEARCH_ITERATION_BONUS = get_env_int("WEB_SEARCH_ITERATION_BONUS")

_LOCAL_EMBEDDING_MODEL = os.environ.get("LOCAL_EMBEDDING_MODEL")
if _LOCAL_EMBEDDING_MODEL is None:
    raise RuntimeError("LOCAL_EMBEDDING_MODEL environment variable is required")
LOCAL_EMBEDDING_MODEL = _LOCAL_EMBEDDING_MODEL.strip()

_LOCAL_RERANKER_MODEL = os.environ.get("LOCAL_RERANKER_MODEL")
if _LOCAL_RERANKER_MODEL is None:
    raise RuntimeError("LOCAL_RERANKER_MODEL environment variable is required")
LOCAL_RERANKER_MODEL = _LOCAL_RERANKER_MODEL.strip()

LOCAL_EMBEDDING_MODELS = [LOCAL_EMBEDDING_MODEL]

# Context allocation ratios (must sum to 1.0)
RATIO_LLM_RESPONSE = 0.25      # Reserve 25% for answer
RATIO_DOCUMENT_CONTEXT = 0.45       # 45% for document chunks (PDF + webpage)
RATIO_SEMANTIC_MEMORY = 0.30   # 30% for recalled semantic memories

# Individual item limits
RATIO_MEMORY_SUMMARIZATION_THRESHOLD = 0.05  # Summarize if > 5% of total window
RATIO_MEMORY_HARD_LIMIT = 0.10               # Truncate if > 10% of total window (fallback)

# Chars per token estimate
CHARS_PER_TOKEN = 4

from app.models.auto_limits import default_auto_limits, merge_auto_limits
from runtime_protocol.context_budget import (
    compute_prefetch_budget as _compute_prefetch_budget,
    load_context_budget_settings,
    resolve_context_budget,
)
from runtime_protocol.thread_advanced_settings import resolve_thread_advanced_settings


def compute_prefetch_budget(context_window: int, budget_overrides: dict | None = None) -> dict:
    """
    Compute character and item-count budgets for the parallel pre-fetch pass.

    Scales proportionally to any context window (4 K → 1 M tokens).
    Ratios come from environment defaults and optional per-request overrides.
    """
    resolved = resolve_context_budget(budget_overrides) if budget_overrides else load_context_budget_settings()
    return _compute_prefetch_budget(context_window, resolved)


def default_thread_settings():
    """Default persisted settings for a thread."""
    return {
        "replans": 1,
        "replans_limit": REPLANS_LIMIT,
        "context_window": DEFAULT_TOKEN_BUDGET,
        "system_role": DEFAULT_SYSTEM_ROLE,
        "tool_instructions": {},
        "custom_instructions": "",
        "hitl_web_approval": False,
        "hitl_canvas_publish": False,
        "canvas_format": default_canvas_format(),
        "use_reranker": False,
        "agent_workflow": {"workflow_id": default_agent_workflow_key()},
        "memory": dict(DEFAULT_THREAD_MEMORY_SETTINGS),
        "auto_limits": default_auto_limits(),
        "context_budget": {},
        "coverage_iterations": {},
    }


def merge_thread_settings(overrides=None):
    """Merge arbitrary overrides onto defaults while preserving known keys."""
    merged = default_thread_settings()
    if isinstance(overrides, dict):
        if "replans" not in overrides:
            if "max_replans" in overrides:
                overrides = {**overrides, "replans": overrides.get("max_replans")}
            elif "max_iterations" in overrides:
                overrides = {**overrides, "replans": overrides.get("max_iterations")}
        merged.update({k: overrides.get(k) for k in merged.keys() if k in overrides})
    try:
        merged["replans"] = max(1, min(REPLANS_LIMIT, int(merged.get("replans", 1))))
    except (TypeError, ValueError):
        merged["replans"] = 1
    agent_workflow = merged.get("agent_workflow")
    if isinstance(agent_workflow, dict):
        workflow_id = agent_workflow.get("workflow_id") or default_agent_workflow_key()
        merged["agent_workflow"] = {"workflow_id": str(workflow_id)}
    else:
        merged["agent_workflow"] = {"workflow_id": default_agent_workflow_key()}
    merged["memory"] = normalize_thread_memory_settings(overrides)
    merged["auto_limits"] = merge_auto_limits(
        overrides.get("auto_limits") if isinstance(overrides, dict) else None
    )
    advanced = resolve_thread_advanced_settings(overrides if isinstance(overrides, dict) else {})
    merged["context_window"] = advanced["context_window"]
    merged["context_budget"] = advanced["context_budget"]
    merged["coverage_iterations"] = advanced["coverage_iterations"]
    return merged


def _get_base_url() -> str:
    return llm_provider_configuration().base_url


def _is_openrouter_url(url: str) -> bool:
    return "openrouter.ai" in str(url or "").casefold()


def _model_catalog_entries(data: object) -> list[dict[str, Any]]:
    models = data.get("data", []) if isinstance(data, dict) else data
    entries: list[dict[str, Any]] = []
    for item in models if isinstance(models, list) else []:
        if isinstance(item, dict):
            entries.append(item)
    return entries


def _model_ids_from_payload(data: object) -> List[str]:
    models = data.get("data", []) if isinstance(data, dict) else data
    ids: List[str] = []
    for item in models if isinstance(models, list) else []:
        if isinstance(item, dict) and item.get("id") not in (None, ""):
            ids.append(str(item["id"]))
        elif isinstance(item, str) and item.strip():
            ids.append(item.strip())
    return ids


async def _fetch_openrouter_embedding_ids(client, base_url: str, headers: Dict[str, str]) -> List[str]:
    try:
        resp = await client.get(f"{base_url}/embeddings/models", headers=headers or None)
    except Exception:
        logger.warning("OpenRouter embedding catalog request failed", exc_info=True)
        return []
    if resp.status_code != 200:
        logger.warning("OpenRouter embedding catalog returned %s", resp.status_code)
        return []
    try:
        return _model_ids_from_payload(resp.json())
    except Exception:
        logger.warning("OpenRouter embedding catalog payload was unreadable", exc_info=True)
        return []


async def fetch_available_models():
    """
    Fetch available models from the LLM API/server (OpenAI-compatible) and categorize as embedding, llm, or unknown.
    Returns:
        dict: {"embedding_models": [...], "llm_models": [...], "unknown_models": [...], "all_models": [...]}
    """
    llm_api_url = os.getenv("LLM_API_URL")
    try:
        if not llm_api_url:
            # Only local models available
            configs = embedding_configs_for_ids([], local_ids=LOCAL_EMBEDDING_MODELS)
            return {
                "embedding_models": [],
                "local_embedding_models": LOCAL_EMBEDDING_MODELS,
                "all_embedding_models": LOCAL_EMBEDDING_MODELS,
                "embedding_model_configs": configs,
                "llm_models": [],
                "all_models": LOCAL_EMBEDDING_MODELS,
                "not_embedding_models": [],
                "not_llm_models": [],
            }
        llm_api_url = llm_provider_configuration(base_url=llm_api_url).base_url

        async with _managed_http_client("llm") as client:
            _api_key, headers = llm_provider_auth()
            resp = await client.get(f"{llm_api_url}/models", headers=headers or None)
            if resp.status_code == 200:
                data = resp.json()
                # OpenAI-compatible: models are in data['data']
                model_ids = _model_ids_from_payload(data)
                provider_embedding_ids = {
                    model_id
                    for model_id in model_ids
                    if is_embedding_model_by_keyword(model_id)
                }
                if _is_openrouter_url(llm_api_url):
                    provider_embedding_ids.update(
                        await _fetch_openrouter_embedding_ids(client, llm_api_url, headers)
                    )

                remote_embedding_models = [
                    model_id
                    for model_id in sorted(provider_embedding_ids)
                    if model_id not in LOCAL_EMBEDDING_MODELS
                ]
                llm_models = [m for m in model_ids if is_llm_model_by_keyword(m)]
                not_embedding_models = [m for m in model_ids if m not in remote_embedding_models and m not in LOCAL_EMBEDDING_MODELS]
                not_llm_models = [m for m in model_ids if m not in llm_models]
                
                # Combine remote models with local models for all_models
                all_embedding_models = LOCAL_EMBEDDING_MODELS + remote_embedding_models
                all_models = LOCAL_EMBEDDING_MODELS + [m for m in model_ids if m not in LOCAL_EMBEDDING_MODELS]
                
                configs = embedding_configs_for_ids(
                    remote_embedding_models,
                    local_ids=LOCAL_EMBEDDING_MODELS,
                )
                result = {
                    "embedding_models": remote_embedding_models,
                    "local_embedding_models": LOCAL_EMBEDDING_MODELS,
                    "all_embedding_models": all_embedding_models,
                    "embedding_model_configs": configs,
                    "llm_models": llm_models,
                    "all_models": all_models,
                    "not_embedding_models": not_embedding_models,
                    "not_llm_models": not_llm_models
                }
                logger.info(f"LLM API/server Models Response: {result}")
                return result
            else:
                error_msg = f"LLM API/server Fetch Failed {resp.status_code}: {resp.text}"
                logger.error(error_msg)
                raise HTTPException(status_code=500, detail=error_msg)
    except Exception as e:
        error_msg = f"Error fetching models from LLM API/server: {str(e)}"
        logger.error(error_msg)
        # Fall back to local-only list
        configs = embedding_configs_for_ids([], local_ids=LOCAL_EMBEDDING_MODELS)
        return {
            "embedding_models": [],  # No remote models available
            "local_embedding_models": LOCAL_EMBEDDING_MODELS,
            "all_embedding_models": LOCAL_EMBEDDING_MODELS,
            "embedding_model_configs": configs,
            "llm_models": [],
            "all_models": LOCAL_EMBEDDING_MODELS,
            "not_embedding_models": [],
            "not_llm_models": [],
        }

# Identify embedding models by keywords in model id
def is_embedding_model_by_keyword(model_id: str) -> bool:
    """
    Returns True if the model id suggests it is an embedding model (by keyword).
    """
    name = model_id.lower()
    keywords = ["embed", "bge", "gte", "e5", "sts", "query", "passage"]
    return any(k in name for k in keywords)

# Identify LLM models by keywords in model id
def is_llm_model_by_keyword(model_id: str) -> bool:
    """
    Returns True if the model id suggests it is an LLM/chat/completion model (by keyword).
    """
    name = model_id.lower()
    # Exclude embedding models
    if is_embedding_model_by_keyword(name):
        return False
    keywords = ["chat", "instruct", "completion", "base", "llama", "mistral", "qwen", "deepseek", "vicuna", "falcon", "gpt", "codellama", "phi", "mixtral", "yi", "zephyr", "dbrx", "command", "orca", "hermes", "openchat", "wizard", "llava", "starling", "solar"]
    return any(k in name for k in keywords)

def get_llm(
    model_name: str,
    temperature: float = 0.0,
    *,
    own_async_transport: bool = False,
):
    """
    Return a configured ChatOpenAI client for the given model.
    """
    from app.http_clients import get_http_client, register_owned_client
    async_client = (
        register_owned_client(httpx.AsyncClient())
        if own_async_transport
        else get_http_client("llm")
    )
    api_key, headers = llm_provider_auth()
    from runtime_protocol.openrouter_chat_extra import merge_chat_openai_kwargs

    kwargs = merge_chat_openai_kwargs(
        {
            "model": model_name,
            "temperature": temperature,
            "base_url": _get_base_url(),
            "api_key": api_key or "sk-no-key-required",
            "default_headers": openai_sdk_default_headers(headers),
            "http_async_client": async_client,
        }
    )
    return ReasoningChatOpenAI(**kwargs)

def get_embedding_model(model_name: str, *, own_async_transport: bool = False):
    """
    Return a configured OpenAIEmbeddings client for the given model.
    """
    if should_use_local_embeddings(model_name):
        return get_local_embedding_model(model_name)

    from app.http_clients import get_http_client, register_owned_client
    api_key, headers = llm_provider_auth()
    return OpenAIEmbeddings(
        model=model_name,
        base_url=_get_base_url(),
        api_key=api_key or "sk-no-key-required",
        default_headers=openai_sdk_default_headers(headers),
        check_embedding_ctx_length=False,
        http_async_client=(
            register_owned_client(httpx.AsyncClient())
            if own_async_transport
            else get_http_client("embeddings")
        ),
    )


async def close_model_client(model: object) -> None:
    """Close only an async transport explicitly assigned to this wrapper.

    LangChain may share its implicit OpenAI transport across otherwise distinct
    wrappers. Closing that implicit client can break a later or concurrent model
    call, so execution-scoped callers must request ``own_async_transport=True``.
    """
    client = getattr(model, "http_async_client", None)
    if client is None:
        return
    from app.http_clients import is_owned_client, release_owned_client
    if not is_owned_client(client):
        return
    release_owned_client(client)
    close = getattr(client, "aclose", None) or getattr(client, "close", None)
    if close is not None:
        result = close()
        if hasattr(result, "__await__"):
            await result


async def embed_query(model_name: str, text: str) -> List[float]:
    model = get_embedding_model(model_name, own_async_transport=True)
    try:
        from app.services.embedding_tokenizer import resolve_embedding_tokenizer
        tokenizer_config, _ = resolve_embedding_tokenizer(model_name)
        return await model.aembed_query(tokenizer_config.format_query_input(text))
    finally:
        await close_model_client(model)


async def embed_document(model_name: str, text: str) -> List[float]:
    """Embed passage-style content using catalog document prefixes."""
    model = get_embedding_model(model_name, own_async_transport=True)
    try:
        from app.services.embedding_tokenizer import resolve_embedding_tokenizer
        tokenizer_config, _ = resolve_embedding_tokenizer(model_name)
        return await model.aembed_query(tokenizer_config.format_document_input(text))
    finally:
        await close_model_client(model)


_local_embed_inference_lock: asyncio.Lock | None = None


def _local_embed_lock() -> asyncio.Lock:
    global _local_embed_inference_lock
    if _local_embed_inference_lock is None:
        _local_embed_inference_lock = asyncio.Lock()
    return _local_embed_inference_lock


def _local_embedding_encode_batch_size() -> int:
    raw = os.environ.get("LOCAL_EMBEDDING_ENCODE_BATCH_SIZE", "32").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 32


class LocalEmbeddingWrapper:
    def __init__(self, model: "SentenceTransformer"):
        self.model = model

    async def _encode_locked(self, texts: List[str], *, batch_size: int) -> List[List[float]]:
        if not texts:
            return []

        async with _local_embed_lock():
            def _encode() -> List[List[float]]:
                embeddings = self.model.encode(
                    texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    batch_size=batch_size,
                )
                return embeddings.tolist()

            return await asyncio.to_thread(_encode)

    async def aembed_documents(self, texts: List[str]) -> List[List[float]]:
        return await self._encode_locked(texts, batch_size=_local_embedding_encode_batch_size())

    async def aembed_query(self, text: str) -> List[float]:
        vectors = await self._encode_locked([text], batch_size=1)
        return vectors[0]


_LOCAL_RERANK_BATCH_SIZE = 32


class LocalRerankerWrapper:
    def __init__(self, model: "CrossEncoder"):
        self.model = model

    @staticmethod
    async def _cancellation_requested(checker: Any) -> bool:
        if checker is None:
            return False
        value = checker()
        if hasattr(value, "__await__"):
            value = await value
        return bool(value)

    async def ascore(
        self,
        query: str,
        passages: List[str],
        *,
        cancellation_checker: Any = None,
    ) -> List[float]:
        if not passages:
            return []
        scores: List[float] = []
        for start in range(0, len(passages), _LOCAL_RERANK_BATCH_SIZE):
            if await self._cancellation_requested(cancellation_checker):
                scores.extend([0.0] * (len(passages) - len(scores)))
                return scores
            batch = passages[start : start + _LOCAL_RERANK_BATCH_SIZE]

            def _score(batch_pairs=batch):
                pairs = [(query, p) for p in batch_pairs]
                batch_scores = self.model.predict(pairs)
                return batch_scores.tolist() if hasattr(batch_scores, "tolist") else list(batch_scores)

            scores.extend(await asyncio.to_thread(_score))
        return scores


_local_embedder_cache: Dict[str, LocalEmbeddingWrapper] = {}
_local_reranker_cache: Dict[str, LocalRerankerWrapper] = {}


def normalize_model_name(name: str) -> str:
    return (name or "").strip()


def is_local_embedding_model(model_name: str) -> bool:
    name = normalize_model_name(model_name)
    return name in LOCAL_EMBEDDING_MODELS


def should_use_local_embeddings(model_name: str) -> bool:
    return is_local_embedding_model(model_name)


def get_local_embedding_model(model_name: str) -> LocalEmbeddingWrapper:
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers is not installed; cannot load local embeddings.")

    name = normalize_model_name(model_name)
    if name not in _local_embedder_cache:
        _device = os.environ.get("EMBEDDING_DEVICE")
        if _device is None:
            raise RuntimeError("EMBEDDING_DEVICE environment variable is required")
        device = _device.strip() or "cpu"
        model = SentenceTransformer(name, device=device, trust_remote_code=True)
        _local_embedder_cache[name] = LocalEmbeddingWrapper(model)
    return _local_embedder_cache[name]


def should_use_local_reranker(model_name: str) -> bool:
    return bool(normalize_model_name(model_name))


def _reranker_max_length(model_name: str) -> int:
    """Use the model's configured context window instead of the CrossEncoder default (512)."""

    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
        value = getattr(config, "max_position_embeddings", None)
        if value is not None and int(value) > 0:
            return int(value)
    except Exception:
        logger.warning("Could not resolve reranker max_length for %s; using 512", model_name, exc_info=True)
    return 512


def get_reranker_model(model_name: Optional[str] = None) -> Optional[LocalRerankerWrapper]:
    name = normalize_model_name(model_name or LOCAL_RERANKER_MODEL)
    if not name:
        return None
    if not should_use_local_reranker(name):
        return None
    if CrossEncoder is None:
        raise RuntimeError("sentence-transformers is not installed; cannot load local reranker.")
    if name not in _local_reranker_cache:
        _device = os.environ.get("RERANKER_DEVICE")
        if _device is None:
            raise RuntimeError("RERANKER_DEVICE environment variable is required")
        device = _device.strip() or "cpu"
        max_length = _reranker_max_length(name)
        model = CrossEncoder(name, device=device, max_length=max_length, trust_remote_code=True)
        _local_reranker_cache[name] = LocalRerankerWrapper(model)
    return _local_reranker_cache[name]

def get_system_prompt(context: str, use_history: bool = False, use_web: bool = False) -> str:
    """
    Constructs a consistent system prompt for the AI assistant across different service nodes.
    """
    sources = ["document context"]
    if use_web:
        sources.append("Web Search results")
    if use_history:
        sources.append("past conversations")
    
    sources_str = " and ".join(sources)

    instructions = [
        "Answer in natural language. Do NOT output JSON, code blocks for tools, or function calls.",
    ]
    
    if use_history:
        instructions.append("If the context contains relevant information from past conversations, incorporate it into your answer and acknowledge it naturally (e.g., 'As we discussed before...').")
    
    if use_web:
        instructions.append("If the web search failed, rely on the document context.")
        
    instructions.append("If the answer is not in the context and you cannot answer it, state that you don't know based on the provided information.")
    
    formatted_instructions = "\n".join([f"{i+1}. {instr}" for i, instr in enumerate(instructions)])
    
    return (
        f"You are a helpful AI assistant. Use the provided {sources_str} to answer the user's question accurately.\n\n"
        f"INSTRUCTIONS:\n{formatted_instructions}\n\n"
        f"CONTEXT:\n{context}"
    )

async def _check_model_exists(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
    extra_catalogs: Sequence[str] = (),
) -> bool:
    """Return whether the model id appears in one of the provider catalogs."""
    catalogs = [f"{base_url}/models", *extra_catalogs]
    _api_key, headers = llm_provider_auth()
    for catalog_url in catalogs:
        try:
            resp = await client.get(catalog_url, headers=headers or None, timeout=15.0)
        except Exception:
            logger.warning("Model catalog request failed for %s", catalog_url, exc_info=True)
            continue
        if resp.status_code != 200:
            continue
        try:
            model_ids = _model_ids_from_payload(resp.json())
        except Exception:
            logger.warning("Model catalog payload was unreadable for %s", catalog_url, exc_info=True)
            continue
        if model_name in model_ids:
            return True
    return False

def _congested_provider_status(status_code: int) -> bool:
    """Return whether a probe status means the provider saw the model, not that it is missing.

    OpenRouter free models such as ``google/gemma-4-31b-it:free`` often 429 a
    1-token readiness ping. 502/503 are the same class of upstream blip. Treat
    those as ready so the composer is not locked as 'unavailable'.
    """
    return status_code in {429, 502, 503}


async def _probe_with_retry(
    client: httpx.AsyncClient, 
    url: str, 
    payload: dict, 
    validator, 
    model_name: str, 
    probe_type: str,
    max_retries: int = 3
) -> bool:
    """Helper to probe an endpoint with retry logic and exponential backoff."""
    for attempt in range(max_retries):
        try:
            _api_key, headers = llm_provider_auth()
            resp = await client.post(url, json=payload, headers=headers or None, timeout=30.0)
            logger.info(f"{probe_type} probe response status for {model_name}: {resp.status_code}")
            
            if validator(resp):
                return True
            if _congested_provider_status(resp.status_code):
                if resp.status_code != 429 and attempt < max_retries - 1:
                    logger.warning(f"{probe_type} model {model_name} returned {resp.status_code}. Retrying...")
                    await asyncio.sleep(2 ** attempt)
                    continue
                logger.warning(
                    "%s probe for %s returned %s; treating the listed model as ready",
                    probe_type,
                    model_name,
                    resp.status_code,
                )
                return True

            # If not 200, but also not a definitive client error (404, 401, 403), retry
            if resp.status_code not in [200, 404, 401, 403] and attempt < max_retries - 1:
                logger.warning(f"{probe_type} model {model_name} returned {resp.status_code}. Retrying...")
                await asyncio.sleep(2 ** attempt)
                continue
            
            break
        except (httpx.ReadTimeout, httpx.ConnectError):
            logger.warning(f"Timeout/Connection error on attempt {attempt + 1} checking {probe_type} model {model_name}")
            if attempt < max_retries - 1:
                await asyncio.sleep(2 ** attempt)
                continue
            break
        except Exception as e:
            logger.exception(f"Exception during {probe_type} probe for {model_name}: %s", e)
            break
    return False


def _embedding_probe_accepted(requested_model: str, payload: object) -> bool:
    """Return whether an OpenAI-compatible embeddings response proves the model is live.

    Hosted routers often echo the Hugging Face id (``Qwen/Qwen3-Embedding-4B``)
    instead of the provider id (``qwen/qwen3-embedding-4b``). A 200 with
    embedding data is still a successful probe.
    """
    if not isinstance(payload, dict):
        return False
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        return False
    resp_model = str(payload.get("model") or "")
    requested = requested_model.lower()
    resolved = resp_model.lower()
    if resolved and requested not in resolved and resolved not in requested:
        logger.warning("Embedding probe resolved model %s -> %s", requested_model, resp_model)
    return True


def _chat_probe_accepted(requested_model: str, payload: object) -> bool:
    """Return whether an OpenAI-compatible chat completion proves the model is live.

    Hosted routers resolve aliases (``~org/model-latest`` → a dated snapshot) and
    often return ``content: null`` on a 1-token ping. That is still a successful
    probe. Reject only a missing or malformed completion.
    """
    if not isinstance(payload, dict):
        return False
    resp_model = str(payload.get("model") or "")
    if resp_model and requested_model not in resp_model and resp_model not in requested_model:
        logger.warning("Chat probe resolved model %s -> %s", requested_model, resp_model)
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    message = choices[0].get("message")
    if not isinstance(message, dict):
        return False
    if message.get("content") is not None:
        return True
    if message.get("tool_calls"):
        return True
    if any(message.get(field) for field in _REASONING_RESPONSE_FIELDS):
        return True
    return choices[0].get("finish_reason") in {"stop", "length", "max_tokens", "eos"}


async def check_chat_model_ready(model_name: str) -> bool:
    """
    Check if the supplied model is a chat model and is ready in the LLM API/server.
    Returns True if ready, False if not ready or not found.
    Robustly retries on transient error codes.
    """
    cache_key = f"chat:{model_name}"
    cached_status = _check_model_ready_cache(cache_key)
    if cached_status is not None:
        return cached_status

    async with _lock_for_model_probe(cache_key):
        cached_status = _check_model_ready_cache(cache_key)
        if cached_status is not None:
            return cached_status
        return await _probe_chat_model_ready(model_name, cache_key)


async def _probe_chat_model_ready(model_name: str, cache_key: str) -> bool:
    base_url = _get_base_url()
    try:
        async with _managed_http_client("llm") as client:
            if not await _check_model_exists(client, base_url, model_name):
                return _update_model_ready_cache(cache_key, False)

            def chat_validator(resp: httpx.Response) -> bool:
                if resp.status_code != 200:
                    return False
                try:
                    return _chat_probe_accepted(model_name, resp.json())
                except Exception:
                    return False

            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1
            }
            
            result = await _probe_with_retry(
                client, 
                f"{base_url}/chat/completions", 
                payload, 
                chat_validator, 
                model_name, 
                "Chat"
            )
            return _update_model_ready_cache(cache_key, result)

    except Exception:
        logging.exception("Exception during chat model readiness check")
        return _update_model_ready_cache(cache_key, False)

def _probe_cache_key(prefix: str, model_name: str) -> str:
    return f"{prefix}:{_get_base_url()}:{model_name}"


def mark_model_vision_unsupported(model_name: str) -> None:
    """Record a runtime vision rejection so later turns skip image payloads for this model."""
    from runtime_protocol.mcp_media import mark_runtime_vision_downgrade

    mark_runtime_vision_downgrade(model_name)
    _update_model_ready_cache(_probe_cache_key("vision", model_name), False)


def is_vision_unsupported_error(exc: BaseException) -> bool:
    """Delegate to the shared runtime-protocol classifier."""
    from runtime_protocol.mcp_media import is_vision_unsupported_error as _classify

    return _classify(exc)


async def check_model_supports_vision(model_name: str) -> bool:
    """
    Probe whether an OpenAI-compatible chat model accepts image_url multimodal input.

    Uses a minimal 1-token completion with a 32×32 PNG data URI. Explicit modality /
    image rejection on 4xx is cached as unsupported. Transient failures retry and may
    fall back to /models input_modalities metadata without permanently poisoning cache.
    """
    cache_key = _probe_cache_key("vision", model_name)
    cached_status = _check_model_ready_cache(cache_key)
    if cached_status is not None:
        return cached_status

    async with _lock_for_model_probe(cache_key):
        cached_status = _check_model_ready_cache(cache_key)
        if cached_status is not None:
            return cached_status
        return await _probe_model_supports_vision(model_name, cache_key)


def _catalog_declares_image_input(model_entry: Mapping[str, Any]) -> bool | None:
    architecture = model_entry.get("architecture")
    if not isinstance(architecture, Mapping):
        return None
    modalities = architecture.get("input_modalities")
    if not isinstance(modalities, list):
        return None
    normalized = {str(item).casefold() for item in modalities if item not in (None, "")}
    if "image" in normalized:
        return True
    if normalized:
        return False
    return None


async def _vision_support_from_model_catalog(
    client: httpx.AsyncClient,
    base_url: str,
    model_name: str,
) -> bool | None:
    """Return whether the provider catalog declares image input for this model id."""

    _api_key, headers = llm_provider_auth()
    try:
        resp = await client.get(f"{base_url}/models", headers=headers or None, timeout=15.0)
    except Exception:
        logger.warning("Vision catalog fallback request failed for %s", model_name, exc_info=True)
        return None
    if resp.status_code != 200:
        logger.warning("Vision catalog fallback for %s returned %s", model_name, resp.status_code)
        return None
    try:
        payload = resp.json()
    except Exception:
        logger.warning("Vision catalog payload unreadable for %s", model_name, exc_info=True)
        return None
    for entry in _model_catalog_entries(payload):
        if str(entry.get("id") or "") != model_name:
            continue
        return _catalog_declares_image_input(entry)
    return None


def _vision_rejection_message(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            error = body.get("error")
            if isinstance(error, dict):
                return str(error.get("message") or "")
            return str(body)
    except Exception:
        pass
    return str(resp.text or "")


async def _probe_model_supports_vision(model_name: str, cache_key: str) -> bool:
    from runtime_protocol.mcp_media import is_vision_unsupported_error, minimal_probe_png_data_uri

    base_url = _get_base_url()
    transient_statuses = {429, 502, 503}
    probe_inconclusive = False
    try:
        async with _managed_http_client("llm") as client:
            probe_uri = minimal_probe_png_data_uri()
            payload = {
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "ping"},
                            {"type": "image_url", "image_url": {"url": probe_uri}},
                        ],
                    }
                ],
                "max_tokens": 1,
            }
            url = f"{base_url}/chat/completions"
            _api_key, headers = llm_provider_auth()
            for attempt in range(3):
                try:
                    resp = await client.post(url, json=payload, headers=headers or None, timeout=30.0)
                except (httpx.ReadTimeout, httpx.ConnectError) as exc:
                    probe_inconclusive = True
                    logger.warning(
                        "Vision probe connection failure for %s on attempt %s: %s",
                        model_name,
                        attempt + 1,
                        exc,
                    )
                    if attempt < 2:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    break
                status = resp.status_code
                logger.info("Vision probe response status for %s: %s", model_name, status)
                if status == 200:
                    try:
                        accepted = _chat_probe_accepted(model_name, resp.json())
                    except Exception:
                        accepted = False
                    if accepted:
                        return _update_model_ready_cache(cache_key, True)
                    snippet = _vision_rejection_message(resp)[:240]
                    logger.warning(
                        "Vision probe for %s returned 200 without a usable completion; snippet=%r",
                        model_name,
                        snippet,
                    )
                    return False
                if status in transient_statuses:
                    probe_inconclusive = True
                    snippet = _vision_rejection_message(resp)[:240]
                    logger.warning(
                        "Vision probe for %s returned %s (transient); snippet=%r",
                        model_name,
                        status,
                        snippet,
                    )
                    if attempt < 2:
                        await asyncio.sleep(2 ** attempt)
                        continue
                    break
                if status in {400, 404, 415, 422}:
                    message = _vision_rejection_message(resp)
                    snippet = message[:240]
                    logger.warning(
                        "Vision probe for %s returned %s; snippet=%r",
                        model_name,
                        status,
                        snippet,
                    )
                    if is_vision_unsupported_error(RuntimeError(message)):
                        return _update_model_ready_cache(cache_key, False)
                    return False
                snippet = _vision_rejection_message(resp)[:240]
                logger.warning(
                    "Vision probe for %s returned %s; snippet=%r",
                    model_name,
                    status,
                    snippet,
                )
                if attempt < 2:
                    await asyncio.sleep(2 ** attempt)
                    continue
                probe_inconclusive = True
                break

            if probe_inconclusive:
                catalog_signal = await _vision_support_from_model_catalog(client, base_url, model_name)
                if catalog_signal is True:
                    logger.info(
                        "Vision probe inconclusive for %s; /models declares image input_modalities",
                        model_name,
                    )
                    return True
                if catalog_signal is False:
                    return _update_model_ready_cache(cache_key, False)
            return False
    except Exception:
        logging.exception("Exception during vision-support check")
        return False


async def check_model_supports_tools(model_name: str) -> bool:
    """
    Check whether the model supports tool/function calling by sending a minimal
    chat request that includes a dummy tool definition.

    Returns:
        True  – model is reachable AND accepted the tool-enabled request (or returned
                a valid response without calling the tool).
        False – the model explicitly reported it does not support tools (HTTP 400
                "does not support tools"), or the model is unreachable / not found.

    The result is cached for the process lifetime so model changes do not
    re-probe a known id.
    """
    cache_key = f"tools:{model_name}"
    cached_status = _check_model_ready_cache(cache_key)
    if cached_status is not None:
        return cached_status

    async with _lock_for_model_probe(cache_key):
        cached_status = _check_model_ready_cache(cache_key)
        if cached_status is not None:
            return cached_status
        return await _probe_model_supports_tools(model_name, cache_key)


async def _probe_model_supports_tools(model_name: str, cache_key: str) -> bool:
    base_url = _get_base_url()
    try:
        async with _managed_http_client("llm") as client:
            if not await _check_model_exists(client, base_url, model_name):
                return _update_model_ready_cache(cache_key, False)

            # Minimal dummy tool — just enough for the server to validate tool support
            dummy_tool = {
                "type": "function",
                "function": {
                    "name": "noop",
                    "description": "No-op tool for capability probing.",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                },
            }
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": "ping"}],
                "tools": [dummy_tool],
                "max_tokens": 1,
            }

            def tools_validator(resp: httpx.Response) -> bool:
                # 400 with "does not support tools" → capability absent
                if resp.status_code == 400:
                    try:
                        body = resp.json()
                        msg = (body.get("error", {}) or {}).get("message", "").lower()
                        if "does not support tools" in msg or "tool" in msg:
                            return False
                    except Exception:
                        pass
                    return False
                # 200 → tools accepted (model may or may not have called the tool)
                return resp.status_code == 200

            result = await _probe_with_retry(
                client,
                f"{base_url}/chat/completions",
                payload,
                tools_validator,
                model_name,
                "ToolSupport",
                max_retries=2,
            )
            return _update_model_ready_cache(cache_key, result)

    except Exception:
        logging.exception("Exception during tool-support check")
        return _update_model_ready_cache(cache_key, False)


async def check_embedding_model_ready(model_name: str, use_cache: bool = True) -> bool:
    """
    Check if the supplied model is an embedding model and is ready in the LLM API/server.
    Returns True if ready, False if not ready or not found.
    Robustly retries on transient error codes.
    """
    if should_use_local_embeddings(model_name):
        try:
            embedder = get_local_embedding_model(model_name)
            await embedder.aembed_query("ping")
            return True
        except Exception as exc:
            logger.error("Local embedding model readiness check failed: %s", exc)
            return False

    cache_key = f"embed:{model_name}"
    if use_cache:
        cached_status = _check_model_ready_cache(cache_key)
        if cached_status is not None:
            return cached_status
        async with _lock_for_model_probe(cache_key):
            cached_status = _check_model_ready_cache(cache_key)
            if cached_status is not None:
                return cached_status
            return await _probe_embedding_model_ready(model_name, cache_key)
    return await _probe_embedding_model_ready(model_name, cache_key)


async def _probe_embedding_model_ready(model_name: str, cache_key: str) -> bool:
    base_url = _get_base_url()
    try:
        async with _managed_http_client("embeddings") as client:
            extra_catalogs = (
                (f"{base_url}/embeddings/models",)
                if _is_openrouter_url(base_url)
                else ()
            )
            if not await _check_model_exists(
                client,
                base_url,
                model_name,
                extra_catalogs=extra_catalogs,
            ):
                return _update_model_ready_cache(cache_key, False)

            def embed_validator(resp: httpx.Response) -> bool:
                if resp.status_code != 200:
                    return False
                try:
                    return _embedding_probe_accepted(model_name, resp.json())
                except Exception:
                    return False

            result = await _probe_with_retry(
                client, 
                f"{base_url}/embeddings", 
                {"model": model_name, "input": "hi"}, 
                embed_validator, 
                model_name, 
                "Embedding"
            )
            return _update_model_ready_cache(cache_key, result)

    except Exception:
        logging.exception("Exception during embedding model readiness check")
        return _update_model_ready_cache(cache_key, False)
