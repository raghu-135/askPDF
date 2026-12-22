from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.services.agent_task_contract import require_valid_task_contract, validate_task_contract


def _valid_config():
    return {
        "llm_model": "openai/gpt-4.1-mini",
        "context_window": 32768,
        "web_search_mode": "off",
        "browser_access_mode": "off",
    }


def test_validate_task_contract_flags_missing_llm_model():
    task = SimpleNamespace(
        id="task-1",
        thread_id="thread-1",
        workflow_id="workflow-1",
        objective="Research",
        status="created",
        version=1,
        config_json={
            "context_window": 4096,
            "web_search_mode": "off",
            "browser_access_mode": "off",
        },
    )
    error = validate_task_contract(task)
    assert error is not None
    assert error["code"] == "task_configuration_invalid"
    assert "configuration.llm_model" in error["missing_fields"]


def test_validate_task_contract_accepts_null_context_budget():
    task = SimpleNamespace(
        id="task-1",
        thread_id="thread-1",
        workflow_id="workflow-1",
        objective="Research",
        status="created",
        version=1,
        config_json={**_valid_config(), "context_budget": None},
    )
    assert validate_task_contract(task) is None


def test_validate_task_contract_rejects_bool_context_window():
    task = SimpleNamespace(
        id="task-1",
        thread_id="thread-1",
        workflow_id="workflow-1",
        objective="Research",
        status="created",
        version=1,
        config_json={**_valid_config(), "context_window": True},
    )
    error = validate_task_contract(task)
    assert error is not None
    assert "configuration.context_window" in error["missing_fields"]


def test_validate_task_contract_requires_integer_version():
    task = SimpleNamespace(
        id="task-1",
        thread_id="thread-1",
        workflow_id="workflow-1",
        objective="Research",
        status="created",
        version=1.5,
        config_json=_valid_config(),
    )
    error = validate_task_contract(task)
    assert error is not None
    assert "version" in error["missing_fields"]


def test_require_valid_task_contract_raises_409():
    task = SimpleNamespace(
        id="task-1",
        thread_id="thread-1",
        workflow_id="workflow-1",
        objective="Research",
        status="created",
        version=1,
        config_json={},
    )
    with pytest.raises(HTTPException) as exc_info:
        require_valid_task_contract(task)
    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "task_configuration_invalid"