from runtime_protocol.deep_research_plan import repair_plan_todo_dependencies


def test_repair_drops_unknown_dependency_todo12_todo5():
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
    repaired, warnings = repair_plan_todo_dependencies(raw)
    assert warnings
    assert "todo-99" in warnings[0]
    todo12 = next(item for item in repaired["todos"] if item["id"] == "todo-12")
    assert todo12["dependency_ids"] == ["todo-5"]