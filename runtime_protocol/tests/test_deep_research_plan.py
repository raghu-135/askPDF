from runtime_protocol.deep_research_plan import plan_dependency_errors


def test_unknown_dependency_returns_structured_error():
    raw = {
        "objective": "Explain pages 8-10",
        "success_criteria": ["Pages summarized"],
        "todos": [
            {
                "id": "todo-5",
                "title": "Read pages",
                "description": "Read",
                "completion_criteria": "Read",
                "dependency_ids": [],
                "profile_id": "document_researcher",
            },
            {
                "id": "todo-12",
                "title": "Synthesize",
                "description": "Write",
                "completion_criteria": "Done",
                "dependency_ids": ["todo-5", "todo-99"],
                "profile_id": "document_researcher",
            },
        ],
    }
    errors = plan_dependency_errors(raw)
    assert errors
    assert errors[0]["code"] == "plan_unknown_dependency"
    assert "todo-99" in errors[0]["message"]