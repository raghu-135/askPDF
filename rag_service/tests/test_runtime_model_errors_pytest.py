from runtime_protocol.model_errors import (
    classify_model_error_message,
    redact_provider_error_text,
    user_facing_model_error,
)


def test_redact_provider_error_text_strips_user_id():
    raw = 'Error: {"error":{"message":"bad","user_id":"secret-123"}}'
    assert "secret-123" not in redact_provider_error_text(raw)
    assert "<redacted>" in redact_provider_error_text(raw)


def test_user_facing_model_error_uses_safe_message_without_raw_secrets():
    payload = user_facing_model_error('{"user_id":"leak"}', {"code": "provider_request_rejected", "retryable": False})
    assert payload["safe_message"]
    assert "leak" not in payload["safe_message"]


def test_classify_model_error_message_ignores_status_digits_in_text():
    classified = classify_model_error_message('Error 401: {"user_id":"acct-1"}')
    assert classified["code"] == "model_call_failed"
    assert "http_status_code" not in classified


def test_classify_model_exception_maps_validation_error_to_model_output_invalid():
    from pydantic import BaseModel, ValidationError

    from runtime_protocol.model_errors import classify_model_exception

    class _Model(BaseModel):
        name: str

    try:
        _Model.model_validate({})
    except ValidationError as exc:
        classified = classify_model_exception(exc)
        assert classified["code"] == "model_output_invalid"
        assert classified["retryable"] is True
    else:
        raise AssertionError("expected ValidationError")


def test_classify_model_exception_uses_typed_http_status():
    from runtime_protocol.model_errors import classify_model_exception

    class Provider401(Exception):
        status_code = 401

    classified = classify_model_exception(Provider401('{"user_id":"acct-1"}'))
    assert classified["code"] == "provider_request_rejected"
    assert classified["http_status_code"] == 401


def test_classify_transport_exception_uses_request_timeout_extension():
    import httpx

    from runtime_protocol.model_errors import classify_transport_exception, user_facing_model_error

    request = httpx.Request("POST", "http://example/v1/chat/completions")
    request.extensions = {"timeout": httpx.Timeout(600.0, connect=10.0)}
    exc = httpx.ReadTimeout("read timed out", request=request)
    classified = classify_transport_exception(exc)
    assert classified is not None
    assert classified["code"] == "llm_request_timeout"
    assert classified["timeout_seconds"] == 600
    payload = user_facing_model_error(str(exc), exc=exc)
    assert "600" in payload["safe_message"]


def test_classify_openai_api_timeout_error_from_failed_request():
    import httpx

    from openai import APITimeoutError
    from runtime_protocol.model_errors import classify_transport_exception, user_facing_model_error

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    request.extensions = {"timeout": httpx.Timeout(600.0)}
    exc = APITimeoutError(request=request)
    classified = classify_transport_exception(exc)
    assert classified is not None
    assert classified["code"] == "llm_request_timeout"
    assert classified["timeout_seconds"] == 600
    payload = user_facing_model_error("Request timed out.", exc=exc)
    assert payload["code"] == "llm_request_timeout"
    assert "timed out after 600" in payload["safe_message"].casefold()


def test_classify_connect_timeout_uses_connect_timeout_component():
    import httpx

    from runtime_protocol.model_errors import classify_transport_exception

    request = httpx.Request("POST", "http://example/v1/chat/completions")
    request.extensions = {"timeout": httpx.Timeout(600.0, connect=15.0)}
    exc = httpx.ConnectTimeout("connect timed out", request=request)
    classified = classify_transport_exception(exc)
    assert classified is not None
    assert classified["timeout_seconds"] == 15


def test_classify_transport_exception_follows_httpx_cause_from_openai_wrapper():
    import httpx

    from openai import APITimeoutError
    from runtime_protocol.model_errors import classify_transport_exception

    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    request.extensions = {"timeout": httpx.Timeout(42.0)}
    inner = httpx.ReadTimeout("read timed out", request=request)
    outer = APITimeoutError(request=request)
    outer.__cause__ = inner
    classified = classify_transport_exception(outer)
    assert classified is not None
    assert classified["timeout_seconds"] == 42
