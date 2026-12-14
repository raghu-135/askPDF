from runtime_protocol.contracts import RUNTIME_TASK_RESULT_TEXT_CHAR_LIMIT, RuntimeTaskResult, RuntimeTaskResultStatus
from runtime_protocol.task_results import normalize_runtime_task_result


def test_runtime_task_result_rejects_oversized_text_without_normalization():
    oversized = "x" * (RUNTIME_TASK_RESULT_TEXT_CHAR_LIMIT + 1)
    try:
        RuntimeTaskResult(status=RuntimeTaskResultStatus.COMPLETED, text=oversized)
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "runtime task result limit" in str(exc)


def test_normalize_runtime_task_result_truncates_oversized_text_with_warning():
    oversized = "y" * (RUNTIME_TASK_RESULT_TEXT_CHAR_LIMIT + 500)
    result = normalize_runtime_task_result({"status": "completed", "text": oversized})
    assert result.text == oversized[:RUNTIME_TASK_RESULT_TEXT_CHAR_LIMIT]
    assert any(item.get("code") == "task_result_text_truncated" for item in result.warnings)
    assert result.status is RuntimeTaskResultStatus.COMPLETED_WITH_WARNINGS