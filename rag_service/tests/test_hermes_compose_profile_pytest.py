import os
from pathlib import Path

import yaml


REPOSITORY_ROOT = Path(
    os.getenv("ASKPDF_REPO_DIR", str(Path(__file__).resolve().parents[2]))
)


def _compose(name: str) -> dict:
    class ComposeLoader(yaml.SafeLoader):
        pass

    ComposeLoader.add_constructor("!reset", lambda loader, node: loader.construct_sequence(node))
    def _compose_override(loader, node):
        if node.id == "sequence":
            return loader.construct_sequence(node)
        return loader.construct_mapping(node)

    ComposeLoader.add_constructor("!override", _compose_override)
    doc = yaml.load((REPOSITORY_ROOT / name).read_text(), Loader=ComposeLoader)
    if name == "docker-compose.yml":
        integration = REPOSITORY_ROOT / "docker-compose.integration.yml"
        if integration.exists():
            integration_doc = yaml.load(integration.read_text(), Loader=ComposeLoader)
            doc.setdefault("services", {}).update(integration_doc.get("services", {}))
    return doc


def test_getting_started_and_readme_document_hermes_vendor_clone():
    getting_started = (REPOSITORY_ROOT / "docs/getting-started.md").read_text()
    readme = (REPOSITORY_ROOT / "README.md").read_text()
    assert "ensure_hermes_upstream_clone.sh" in getting_started
    assert "ensure_hermes_upstream_clone.sh" in readme


def test_example_environment_enables_hermes_with_distinct_placeholder_tokens():
    values = {}
    for line in (REPOSITORY_ROOT / ".env.example").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value

    assert values["COMPOSE_PROFILES"] == "hermes"
    assert values["HERMES_RUNTIME_TOKEN"] != values["HERMES_API_TOKEN"]
    assert values["HERMES_API_TOKEN"].startswith("replace-with-")


def test_bootstrap_profiles_defer_mcp_to_isolated_run_profiles():
    paths = [
        "hermes_runtime/config.yaml",
        "hermes_runtime/profiles/askpdf-deep-offline/config.yaml",
        "hermes_runtime/profiles/askpdf-deep-external/config.yaml",
    ]
    for relative_path in paths:
        config = yaml.safe_load((REPOSITORY_ROOT / relative_path).read_text())
        assert config["mcp_servers"] == {}
        assert config["auxiliary"]["title_generation"]["enabled"] is False


def test_gateway_overlay_dockerfile_installs_patch_via_site_packages_pth():
    dockerfile = (REPOSITORY_ROOT / "hermes_runtime/Dockerfile.gateway").read_text()
    assert "askpdf-hermes-pinned.pth" in dockerfile
    assert "hermes_runtime/hermes_pinned_patch" in dockerfile
    assert "runtime_protocol" in dockerfile
    assert "/opt/askpdf-pylib" in dockerfile


def test_real_hermes_gateway_uses_built_upstream_service():
    services = _compose("docker-compose.yml")["services"]
    assert services["hermes-real"]["build"]["additional_contexts"]["hermes-upstream"] == "service:hermes-upstream-real"
    assert (
        services["hermes-real"]["depends_on"]["hermes-upstream-real"]["condition"] == "service_completed_successfully"
    )


def test_main_compose_keeps_pinned_real_hermes_opt_in():
    services = _compose("docker-compose.yml")["services"]
    for name in (
        "frontend",
        "rag-service",
        "langgraph-runtime",
        "env-secrets",
        "postgresql",
        "weaviate",
        "browser-capture",
    ):
        assert "profiles" not in services[name]
    hermes = services["hermes"]
    adapter = services["hermes-runtime"]
    assert hermes["profiles"] == ["hermes"]
    assert adapter["profiles"] == ["hermes"]
    assert any(str(entry).startswith("HERMES_GATEWAY_HOME=") for entry in adapter["environment"])
    assert services["hermes-config-init"]["profiles"] == ["hermes"]
    assert hermes["build"]["dockerfile"] == "hermes_runtime/Dockerfile.gateway"
    assert hermes["build"]["additional_contexts"]["hermes-upstream"] == "service:hermes-upstream"
    vendor_check = services["hermes-vendor-check"]
    assert "hermes_upstream_vendor_gate.sh" in " ".join(vendor_check["entrypoint"])
    upstream = services["hermes-upstream"]
    assert upstream["build"]["context"] == ".vendor/hermes-agent"
    assert upstream["depends_on"]["hermes-vendor-check"]["condition"] == "service_completed_successfully"
    assert upstream["entrypoint"] == ["/bin/true"]
    assert hermes["depends_on"]["hermes-upstream"]["condition"] == "service_completed_successfully"
    assert hermes["healthcheck"]["test"][-1].endswith("/health")
    assert "ASKPDF_HERMES_COMPAT_ENABLED=1" in set(hermes["environment"])
    assert "LLM_API_URL=${LLM_API_URL:?LLM_API_URL must be set in .env}" in set(hermes["environment"])
    assert "OPENAI_BASE_URL=${LLM_API_URL:?LLM_API_URL must be set in .env}" in set(hermes["environment"])
    assert "./hermes_runtime/hermes_pinned_patch:/opt/askpdf-hermes-pinned-patch:ro" in hermes["volumes"]
    assert "./runtime_protocol:/opt/askpdf-pylib/runtime_protocol:ro" in hermes["volumes"]
    assert "PYTHONPATH=/opt/askpdf-hermes-pinned-patch:/opt/askpdf-pylib" in set(hermes["environment"])
    assert adapter["healthcheck"]["test"][-1].endswith("/readyz")
    assert "HERMES_API_URL=http://hermes:8642" in set(adapter["environment"])
    assert any(entry.startswith("HERMES_GATEWAY_HOME=") for entry in adapter["environment"])
    assert any(
        entry.startswith("HERMES_RUNTIME_WORKERS=")
        for entry in adapter["environment"]
    )
    assert adapter["depends_on"]["hermes"]["condition"] == "service_healthy"
    assert "COMPOSE_PROFILES" not in services["rag-service"].get("environment", {})
    assert services["rag-service"]["env_file"][0]["path"] == ".env"


def test_main_compose_generates_service_secrets_before_app_start():
    services = _compose("docker-compose.yml")["services"]
    init = services["env-secrets"]
    assert init["image"] == "python:3.11-slim"
    assert "/work/scripts/fill_env_secrets.py" in init["command"]
    assert "/secrets/runtime.env" in init["command"]
    for name in (
        "frontend",
        "rag-service",
        "langgraph-runtime",
        "hermes-config-init",
        "hermes",
        "hermes-runtime",
    ):
        assert services[name]["depends_on"]["env-secrets"]["condition"] == "service_completed_successfully"
        volumes = services[name].get("volumes") or []
        assert any(str(volume).endswith("env_secrets:/secrets:ro") or str(volume) == "env_secrets:/secrets:ro" for volume in volumes)
        assert any("docker_load_env_secrets.sh" in str(volume) for volume in volumes)
    assert services["hermes"]["entrypoint"][-1] == "/opt/hermes/docker/entrypoint-dispatch.sh"
    assert "ASKPDF_CLEAR_ENV=LANGGRAPH_RUNTIME_BINDING_SECRET,HERMES_API_TOKEN" in set(
        services["rag-service"]["environment"]
    )
    for name, command in {
        "frontend": ["node", "server.js"],
        "rag-service": ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"],
        "langgraph-runtime": ["uvicorn", "langgraph_runtime.main:app", "--host", "0.0.0.0", "--port", "8100"],
        "hermes-config-init": ["python", "-m", "hermes_runtime.profile_manager"],
        "hermes": ["gateway"],
        "hermes-runtime": ["uvicorn", "hermes_runtime.main:app", "--host", "0.0.0.0", "--port", "8200"],
    }.items():
        assert services[name]["command"] == command, name


def test_dev_hermes_runtime_does_not_inherit_control_plane_mcp_transport():
    services = _compose("docker-compose.cloud-agent.override.yml")["services"]
    assert services["hermes-runtime"]["environment"]["MCP_TRANSPORT"] == "loopback_http"
    assert services["hermes-runtime"]["environment"]["MCP_LOOPBACK_URL"] == "http://rag-service:8000/internal/mcp/"


def test_hermes_bootstrap_has_explicit_complete_environment():
    services = _compose("docker-compose.yml")["services"]
    bootstrap = services["hermes-config-init"]
    assert bootstrap.get("env_file") == []
    assert {
        "HERMES_DATA_ROOT", "HERMES_CONFIG_TEMPLATE_ROOT",
        "HERMES_MODEL_CONTEXT_LENGTH", "HERMES_PROFILE_ROOT", "HERMES_PROFILE_UID",
        "HERMES_PROFILE_GID", "HERMES_API_TOKEN",
        "LLM_API_URL", "OPENAI_API_KEY",
    } <= {entry.split("=", 1)[0] for entry in bootstrap["environment"]}


def test_runtime_integration_bootstrap_allowlists_provider_credential():
    bootstrap = _compose("docker-compose.yml")["services"]["integration-hermes-config-init"]
    assert "OPENAI_API_KEY" in bootstrap["environment"]
    assert "LLM_API_URL" in bootstrap["environment"]


def test_pinned_contract_copies_match_authoritative_module():
    from runtime_protocol.hermes_contract import HERMES_CONFIG_SCHEMA_VERSION, HERMES_REVISION

    root = REPOSITORY_ROOT
    assert HERMES_REVISION in (root / "docker-compose.yml").read_text()
    assert HERMES_REVISION in (root / "docker-compose.yml").read_text()
    assert 'profiles: ["real-hermes"]' in (root / "docker-compose.yml").read_text() or "real-hermes" in (
        root / "docker-compose.yml"
    ).read_text()
    assert HERMES_REVISION in (root / "hermes_fake/fixtures/run_events.json").read_text()
    assert f"_config_version: {HERMES_CONFIG_SCHEMA_VERSION}" in (root / "hermes_runtime/config.yaml").read_text()


def test_control_plane_and_gateway_use_one_pinned_contract():
    from runtime_protocol.hermes_contract import HERMES_OFFLINE_PROFILE, HERMES_PROFILE_NAMES
    from app.runtime import hermes_profile
    from hermes_runtime import profile_manager

    assert hermes_profile.HERMES_OFFLINE_PROFILE == HERMES_OFFLINE_PROFILE
    assert profile_manager.HERMES_PROFILE_NAMES is HERMES_PROFILE_NAMES
    assert not (REPOSITORY_ROOT / "hermes_runtime/pinned_contract.py").exists()
    assert not (REPOSITORY_ROOT / "rag_service/app/runtime/hermes_pinned_contract.py").exists()


def test_runtime_integration_compose_uses_the_same_pinned_real_hermes():
    compose = _compose("docker-compose.yml")
    assert "hermes-fake" not in compose["services"]
    hermes_build = compose["services"]["integration-hermes"]["build"]
    assert hermes_build["dockerfile"] == "hermes_runtime/Dockerfile.gateway"
    assert hermes_build["additional_contexts"]["hermes-upstream"] == "service:hermes-upstream"
    assert (
        compose["services"]["integration-hermes"]["depends_on"]["hermes-upstream"]["condition"]
        == "service_completed_successfully"
    )
    assert compose["services"]["integration-hermes"]["environment"]["ASKPDF_HERMES_COMPAT_ENABLED"] == "1"
    assert "./hermes_runtime/hermes_pinned_patch:/opt/askpdf-hermes-pinned-patch:ro" in compose["services"]["integration-hermes"]["volumes"]
    assert "./runtime_protocol:/opt/askpdf-pylib/runtime_protocol:ro" in compose["services"]["integration-hermes"]["volumes"]
    assert compose["services"]["integration-hermes"]["environment"]["PYTHONPATH"] == "/opt/askpdf-hermes-pinned-patch:/opt/askpdf-pylib"
    assert compose["services"]["integration-hermes"]["depends_on"]["integration-rag-service"]["condition"] == "service_started"
    control_plane = compose["services"]["integration-rag-service"]
    assert control_plane["environment"]["HERMES_RUNTIME_URL"] == "http://hermes-runtime:8200"
    assert control_plane["environment"]["ASKPDF_MCP_REQUIRED"] == "true"
    service = compose["services"]["integration-hermes-runtime"]
    assert service["environment"]["HERMES_API_URL"] == "http://hermes:8642"
    assert service["environment"]["ASKPDF_MCP_REQUIRED"] == "true"
    assert service["depends_on"]["integration-rag-service"]["condition"] == "service_started"
    assert service["healthcheck"]["test"][-1].endswith("/readyz")
    assert "HERMES_RUNTIME_TOKEN" in service["environment"]
    assert "API_SERVER_KEY" not in service["environment"]


def test_control_plane_test_runner_does_not_inherit_ci_loopback_mcp():
    environment = _compose("docker-compose.yml")["services"]["test-runner"]["environment"]
    assert "MCP_TRANSPORT=in_process" in environment
    assert "PYTHONPATH=/workspace:/app" in environment
    assert "MCP_LOOPBACK_URL=http://127.0.0.1:8000/internal/mcp/" in environment
    assert "ASKPDF_MCP_URL=http://127.0.0.1:8000/internal/mcp/" in environment


def test_ci_environment_includes_hermes_mcp_urls():
    values = {}
    for line in (REPOSITORY_ROOT / ".env.ci").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value
    assert values["MCP_TRANSPORT"] == "loopback_http"
    assert values["ASKPDF_MCP_URL"] == "http://rag-service:8000/internal/mcp/"
    assert values["ASKPDF_MCP_HEALTH_URL"] == "http://rag-service:8000/health"
    assert values["HERMES_API_URL"] == "http://hermes:8642"


def test_ci_environment_includes_control_plane_startup_settings():
    values = {}
    for line in (REPOSITORY_ROOT / ".env.ci").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key] = value

    assert {
        "LOCAL_EMBEDDING_MODEL": "BAAI/bge-m3",
        "LOCAL_RERANKER_MODEL": "BAAI/bge-reranker-v2-m3",
        "EMBEDDING_DEVICE": "cpu",
        "RERANKER_DEVICE": "cpu",
        "MAX_TOOL_INSTRUCTION_CHARS": "500",
        "MAX_ITERATIONS_SUFFICIENT_COVERAGE": "2",
        "MAX_ITERATIONS_PROBABLY_SUFFICIENT_COVERAGE": "4",
        "WEB_SEARCH_ITERATION_BONUS": "2",
    }.items() <= values.items()


def _compose_services_for_profiles(active_profiles: set[str]) -> list[str]:
    """Mirror Compose profile selection without invoking the Docker CLI in test-runner."""
    services = _compose("docker-compose.yml")["services"]
    enabled: list[str] = []
    for name, service in services.items():
        profiles = service.get("profiles")
        if not profiles:
            enabled.append(name)
        elif active_profiles.intersection(profiles):
            enabled.append(name)
    return enabled


def test_compose_service_counts_by_profile():
    assert len(_compose_services_for_profiles(set())) == 7
    assert len(_compose_services_for_profiles({"hermes"})) == 12
    assert len(_compose_services_for_profiles({"test"})) == 12
    assert len(_compose_services_for_profiles({"integration"})) == 18


def test_rag_service_image_is_shared_across_compose_builds():
    services = _compose("docker-compose.yml")["services"]
    assert services["rag-service"]["image"] == "askpdf-rag-service"
    assert services["integration-rag-service"]["image"] == "askpdf-rag-service"


def test_main_compose_does_not_mount_the_project_environment_into_hermes():
    hermes = _compose("docker-compose.yml")["services"]["hermes"]
    assert all(".env:" not in volume for volume in hermes.get("volumes", []))
