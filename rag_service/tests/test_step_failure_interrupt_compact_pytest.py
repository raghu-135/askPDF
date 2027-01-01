from app.product_orchestration.interrupts import normalize_pending_interrupt_payload


def test_task_step_failure_interrupt_preserves_full_retry_attempt_details():
    payload = {
        "type": "task_step_failure",
        "kind": "pause",
        "status": "pending",
        "response_operation": "run.resume",
        "allowed_actions": ["retry", "cancel"],
        "resume_version": 1,
        "step_failure": {
            "step_kind": "todo",
            "todo_id": "todo-2",
            "error_code": "model_output_retries_exhausted",
            "attempts": [
                {
                    "attempt": 1,
                    "validation_errors": ["Provide exactly one of source_id or pages, not both"],
                },
                {
                    "attempt": 2,
                    "validation_errors": ["cursor must be a read_context continuation token"],
                    "nested": {"depth": {"level4": {"level5": "keep-me"}}},
                },
            ],
            "model_output_retry": {
                "max_retries": 2,
                "attempts": [
                    {
                        "attempt": 1,
                        "validation_errors": ["Provide exactly one of source_id or pages, not both"],
                    }
                ],
            },
        },
    }
    normalized = normalize_pending_interrupt_payload(payload)
    step_failure = normalized["step_failure"]
    assert step_failure["attempts"][0]["validation_errors"] == [
        "Provide exactly one of source_id or pages, not both"
    ]
    assert step_failure["model_output_retry"]["attempts"][0]["attempt"] == 1
    assert step_failure["attempts"][1]["nested"]["depth"]["level4"]["level5"] == "keep-me"