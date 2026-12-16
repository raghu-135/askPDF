from pathlib import Path
import json
import os
import time

import pytest

from hermes_runtime.hermes_pinned_patch.sitecustomize import _apply_initial_tool_requirement, _context_header_digests
from runtime_protocol.provider_tool_schema import provider_compatible_function_tools
import hermes_runtime.profile_manager as profile_manager


def test_initial_tool_requirement_is_profile_local_and_consumed_once() -> None:
    agent = type("Agent", (), {"_askpdf_require_initial_tool": True})()
    first = _apply_initial_tool_requirement(agent, {"tools": [{"type": "function"}]})
    second = _apply_initial_tool_requirement(agent, {"tools": [{"type": "function"}]})
    unrelated = _apply_initial_tool_requirement(type("Agent", (), {})(), {"tools": [{"type": "function"}]})

    assert first["tool_choice"] == "required"
    assert "tool_choice" not in second
    assert "tool_choice" not in unrelated


def test_provider_compatible_function_tools_matches_hermes_emission_contract() -> None:
    tools = provider_compatible_function_tools([
        {
            "type": "function",
            "function": {
                "name": "research_canvas",
                "parameters": {
                    "$defs": {"Claim": {"type": "object", "properties": {"text": {"type": "string"}}}},
                    "properties": {"claims": {"type": "array", "items": {"$ref": "#/$defs/Claim"}}},
                },
            },
        }
    ])
    payload = json.dumps(tools)
    assert "$defs" not in payload
    assert "$ref" not in payload
from hermes_runtime.profile_manager import RunProfileManager, configured_context_length, render_bootstrap_config


def _managed(profile: str, tools: list[str], model: str, provider: str, context: int) -> dict:
    return {
        "profile_id": "policy-id", "instructions": "research",
        "mcp": {"server": "askpdf", "runtime_profile": profile, "allowed_tool_ids": tools},
        "model_policy": {"model": model, "provider": provider}, "skills": {"enabled": []},
        "memory": {"persistent": False}, "delegation": {"enabled": True},
        "limits": {"max_output_chars": 12000, "max_duration_seconds": 300, "max_event_count": 200},
        "context_window": context, "task_policy": {"builtin_only": True},
    }


def test_bootstrap_generates_minimal_owner_only_environment(monkeypatch, tmp_path: Path):
    template_root = Path(profile_manager.__file__).resolve().parent
    monkeypatch.setenv("HERMES_CONFIG_TEMPLATE_ROOT", str(template_root))
    monkeypatch.setenv("HERMES_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("HERMES_MODEL_CONTEXT_LENGTH", "64000")
    monkeypatch.setenv("HERMES_API_TOKEN", "upstream-hermes-token-32-characters")
    monkeypatch.setenv("LLM_API_URL", "http://provider.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "provider-key")

    render_bootstrap_config()

    expected_env = (
        "API_SERVER_KEY=upstream-hermes-token-32-characters\n"
        "OPENAI_BASE_URL=http://provider.test/v1\n"
        "OPENAI_API_KEY=provider-key\n"
    )
    for path in (
        tmp_path / ".env",
        tmp_path / "profiles/askpdf-deep-offline/.env",
        tmp_path / "profiles/askpdf-deep-external/.env",
    ):
        assert path.read_text() == expected_env
        assert path.stat().st_mode & 0o777 == 0o600
    assert 'provider: custom' in (tmp_path / "config.yaml").read_text()


@pytest.mark.parametrize("value", [64000, 65536, 131072])
def test_run_profile_renders_exact_context_and_header(monkeypatch, tmp_path: Path, value: int):
    monkeypatch.setenv("HERMES_MODEL_CONTEXT_LENGTH", str(value))
    monkeypatch.setenv("HERMES_API_TOKEN", "gateway-secret")
    monkeypatch.setenv("LLM_API_URL", "http://provider.test/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "provider-secret")
    monkeypatch.setenv("HERMES_PROFILE_UID", str(os.getuid()))
    monkeypatch.setenv("HERMES_PROFILE_GID", str(os.getgid()))
    monkeypatch.setenv("ASKPDF_MCP_URL", "http://mcp.test/internal/mcp/")
    manager = RunProfileManager(str(tmp_path))
    profile = manager.create(
        run_id=f"run-{value}", context_token="signed.token",
        managed_profile=_managed("askpdf-deep-offline", ["search_documents"], f"model-{value}", "lmstudio", value),
    )
    name = profile.name
    config = (tmp_path / name / "config.yaml").read_text()
    assert f"context_length: {value}" in config
    assert f'default: "model-{value}"' in config
    assert 'provider: "custom"' in config
    assert "base_url: \"http://provider.test/v1\"" in config
    assert "api_server:\n    enabled: false" in config
    assert "title_generation:\n    enabled: false" in config
    assert "free_only: true" in config
    assert "tool_search:\n    enabled: off" in config
    assert "disabled_toolsets:" in config
    assert "X-AskPDF-Execution-Context" in config
    assert f"  {profile.mcp_server_name}:" in config
    assert f'name: "{profile.name}"' in config
    assert f'config_fingerprint: "{profile.activation_fingerprint}"' in config
    assert profile.mcp_server_name.startswith("askpdf_")
    assert 'X-AskPDF-Execution-Context: "signed.token"' in config
    profile_env = (tmp_path / name / ".env").read_text()
    assert "API_SERVER_KEY=gateway-secret" in profile_env
    assert "OPENAI_BASE_URL=http://provider.test/v1" in profile_env
    assert "LLM_API_URL=" not in profile_env
    assert "ASKPDF_MCP_EXECUTION_CONTEXT" not in profile_env
    assert "OPENAI_API_KEY=provider-secret" in profile_env
    assert all(value not in config for value in ("gateway-secret", "provider-secret"))
    assert ((tmp_path / name / "config.yaml").stat().st_mode & 0o777) == 0o600
    assert ((tmp_path / name / ".env").stat().st_mode & 0o777) == 0o600
    assert manager.verify(profile) is True
    (tmp_path / name / "config.yaml").write_text(config + "\n# tampered")
    assert manager.verify(profile) is False
    manager.retire(profile)
    assert (tmp_path / name / "logs").is_dir()
    assert not (tmp_path / name / ".env").exists()
    retired_config = (tmp_path / name / "config.yaml").read_text()
    assert "mcp_servers: {}" in retired_config
    assert "title_generation:\n    enabled: false" in retired_config
    assert "X-AskPDF-Execution-Context" not in retired_config
    assert "provider.test" not in retired_config
    assert (tmp_path / name / ".askpdf-retired.json").is_file()


@pytest.mark.parametrize("value", ["", "true", "2047", "32768", "bad"])
def test_profile_context_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("HERMES_MODEL_CONTEXT_LENGTH", value)
    with pytest.raises(RuntimeError):
        configured_context_length()


def test_run_profiles_are_isolated_and_stale_profiles_are_swept(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("HERMES_MODEL_CONTEXT_LENGTH", "64000")
    monkeypatch.setenv("HERMES_API_TOKEN", "gateway-secret")
    monkeypatch.setenv("LLM_API_URL", "http://provider.test/v1")
    monkeypatch.setenv("HERMES_PROFILE_UID", str(os.getuid()))
    monkeypatch.setenv("HERMES_PROFILE_GID", str(os.getgid()))
    monkeypatch.setenv("ASKPDF_MCP_URL", "http://mcp.test/internal/mcp/")
    manager = RunProfileManager(str(tmp_path))
    first = manager.create(run_id="run-one", context_token="one.token", managed_profile=_managed("askpdf-deep-offline", ["search_documents"], "model-one", "lmstudio", 64000))
    second = manager.create(run_id="run-two", context_token="two.token", managed_profile=_managed("askpdf-deep-external", ["search_web"], "model-two", "lmstudio", 64000))
    assert first.name != second.name
    assert 'X-AskPDF-Execution-Context: "one.token"' in (tmp_path / first.name / "config.yaml").read_text()
    assert 'X-AskPDF-Execution-Context: "two.token"' in (tmp_path / second.name / "config.yaml").read_text()
    manager.retire(first)
    old = time.time() - 3600
    os.utime(tmp_path / first.name, (old, old))
    assert manager.sweep_stale(max_age_seconds=60) == 1
    assert not (tmp_path / first.name).exists()
    assert (tmp_path / second.name).exists()


def test_activated_header_proof_distinguishes_sequential_profiles():
    first = {"askpdf_first": {"headers": {"X-AskPDF-Execution-Context": "one.token"}}}
    second = {"askpdf_second": {"headers": {"x-askpdf-execution-context": "two.token"}}}

    first_digest = _context_header_digests(first)
    second_digest = _context_header_digests(second)

    assert first_digest["askpdf_first"] != second_digest["askpdf_second"]
    assert "one.token" not in str(first_digest)
    assert "two.token" not in str(second_digest)


def test_run_profile_accepts_operator_owned_context_window(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("HERMES_MODEL_CONTEXT_LENGTH", "64000")
    monkeypatch.setenv("HERMES_API_TOKEN", "gateway-secret")
    monkeypatch.setenv("LLM_API_URL", "http://provider.test/v1")
    monkeypatch.setenv("HERMES_PROFILE_UID", str(os.getuid()))
    monkeypatch.setenv("HERMES_PROFILE_GID", str(os.getgid()))
    monkeypatch.setenv("ASKPDF_MCP_URL", "http://mcp.test/internal/mcp/")
    manager = RunProfileManager(str(tmp_path))
    profile = manager.create(
        run_id="run-generic", context_token="signed.token",
        managed_profile=_managed("askpdf-deep-offline", ["search_documents"], "generic-model", "custom", 64000),
    )
    config = (tmp_path / profile.name / "config.yaml").read_text()
    assert "context_length: 64000" in config
    assert 'provider: "custom"' in config
