from runtime_protocol.execution_task_context import (
    artifact_task_id_from_extensions,
    bind_task_id_extensions,
    task_id_from_extensions,
)


def test_task_id_from_extensions_prefers_canonical_task_id():
    assert task_id_from_extensions({"task_id": "task-1", "agent_task_id": "legacy"}) == "task-1"


def test_task_id_from_extensions_reads_legacy_agent_task_id():
    assert task_id_from_extensions({"agent_task_id": "task-legacy"}) == "task-legacy"


def test_artifact_task_id_ignores_run_id_token_fallback():
    run_id = "run-ordinary-chat"
    assert artifact_task_id_from_extensions({"task_id": run_id}, run_id=run_id) is None
    assert artifact_task_id_from_extensions(
        {"task_id": run_id, "approval_task_id": "task-real"},
        run_id=run_id,
    ) == "task-real"


def test_bind_task_id_extensions_writes_both_keys():
    merged = bind_task_id_extensions({"runtime": "hermes"}, "task-42")
    assert merged["task_id"] == "task-42"
    assert merged["agent_task_id"] == "task-42"
    assert merged["runtime"] == "hermes"