import httpx
import pytest

from app.models.llm_server_client import (
    _model_ready_cache,
    check_model_supports_vision,
    mark_model_vision_unsupported,
)


@pytest.mark.asyncio
async def test_vision_probe_supported_and_cached(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model_id = "vision-model"
    _model_ready_cache.clear()
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": model_id}]})
        posts.append(request.url.path)
        return httpx.Response(
            200,
            json={"model": model_id, "choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.http_clients.get_http_client", lambda _name: client)
    assert await check_model_supports_vision(model_id) is True
    assert await check_model_supports_vision(model_id) is True
    assert len(posts) == 1


@pytest.mark.asyncio
async def test_vision_probe_text_only_400_cached_false(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model_id = "text-only"
    _model_ready_cache.clear()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": model_id}]})
        return httpx.Response(400, json={"error": {"message": "Model does not support image input"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.http_clients.get_http_client", lambda _name: client)
    assert await check_model_supports_vision(model_id) is False
    assert await check_model_supports_vision(model_id) is False


@pytest.mark.asyncio
async def test_vision_probe_missing_from_models_still_probes_without_negative_cache(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model_id = "unlisted-vision"
    _model_ready_cache.clear()
    post_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "other-model"}]})
        post_count["n"] += 1
        return httpx.Response(
            200,
            json={"model": model_id, "choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.http_clients.get_http_client", lambda _name: client)
    assert await check_model_supports_vision(model_id) is True
    cache_key = f"vision:http://localhost:1234/v1:{model_id}"
    assert _model_ready_cache.get(cache_key) is True
    assert post_count["n"] == 1


@pytest.mark.asyncio
async def test_vision_probe_does_not_cache_transient_429(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model_id = "vision-flaky"
    _model_ready_cache.clear()
    post_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": model_id}]})
        post_count["n"] += 1
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.http_clients.get_http_client", lambda _name: client)
    assert await check_model_supports_vision(model_id) is False
    assert await check_model_supports_vision(model_id) is False
    assert post_count["n"] == 6
    cache_key = f"vision:http://localhost:1234/v1:{model_id}"
    assert cache_key not in _model_ready_cache


@pytest.mark.asyncio
async def test_vision_probe_uses_32x32_png_payload(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model_id = "vision-32"
    _model_ready_cache.clear()
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": model_id}]})
        payload = __import__("json").loads(request.content.decode())
        content = payload["messages"][0]["content"]
        image_block = next(block for block in content if block.get("type") == "image_url")
        seen_urls.append(image_block["image_url"]["url"])
        return httpx.Response(
            200,
            json={"model": model_id, "choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.http_clients.get_http_client", lambda _name: client)
    assert await check_model_supports_vision(model_id) is True
    assert seen_urls
    from runtime_protocol.mcp_media import minimal_probe_png_data_uri

    assert seen_urls[0] == minimal_probe_png_data_uri()


@pytest.mark.asyncio
async def test_vision_probe_catalog_image_fallback_on_transient_429(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    model_id = "vision-catalog-fallback"
    _model_ready_cache.clear()
    post_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [{
                        "id": model_id,
                        "architecture": {"input_modalities": ["text", "image"]},
                    }]
                },
            )
        post_count["n"] += 1
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("app.http_clients.get_http_client", lambda _name: client)
    assert await check_model_supports_vision(model_id) is True
    cache_key = f"vision:http://localhost:1234/v1:{model_id}"
    assert cache_key not in _model_ready_cache
    assert post_count["n"] == 3


def test_mark_model_vision_unsupported_updates_cache(monkeypatch):
    monkeypatch.setenv("LLM_API_URL", "http://localhost:1234/v1")
    _model_ready_cache.clear()
    mark_model_vision_unsupported("downgraded-model")
    assert _model_ready_cache.get("vision:http://localhost:1234/v1:downgraded-model") is False