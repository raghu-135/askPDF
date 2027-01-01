import pytest

from app.models.deep_research import DeepResearchPlanProposal, DeepResearchTodoProposal, SubagentProfileId
from app.services.agent_task_budgets import capped_tranche_increment, initial_budget_state, normalize_budget_state
from app.tools.contracts import InspectDocumentRequest


def test_capped_tranche_increment_stops_at_limit():
    state = initial_budget_state({"max_model_calls": 2})
    state["tranche_usage"]["model_calls"] = 2
    assert capped_tranche_increment(state, "model_calls", 5) == 0
    state["tranche_usage"]["model_calls"] = 1
    assert capped_tranche_increment(state, "model_calls", 5) == 1


def test_inspect_document_request_coerces_int_cursor():
    req = InspectDocumentRequest(document_id="doc-1", cursor=0)
    assert isinstance(req.cursor, str)
    assert req.cursor


def test_inspect_document_request_coerces_string_digit_cursor():
    req = InspectDocumentRequest(document_id="doc-1", cursor="0")
    assert isinstance(req.cursor, str)
    assert req.cursor


def test_read_context_request_rejects_long_expansion():
    from app.tools.contracts import ReadContextToolArguments
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ReadContextToolArguments(source_id="src_abc", expansion="long")  # type: ignore[arg-type]


def test_read_context_request_rejects_invalid_cursors():
    from app.tools.contracts import ReadContextToolArguments
    from pydantic import ValidationError

    for cursor in ("page_size", "start", "0", "section", ""):
        with pytest.raises(ValidationError):
            ReadContextToolArguments(source_id="src_abc", cursor=cursor)


def test_read_context_request_accepts_compact_continuation_token():
    from app.tools.contracts import ReadContextToolArguments
    from app.tools.retrieval_knowledge import _context_cursor

    token = _context_cursor(
        manifest_id="manifest-1",
        generation="generation-1",
        source_version="source-1",
        anchor_chunk_id="chunk-1",
        expansion="section",
        token_budget=512,
        tokenizer_fingerprint="tokenizer-1",
        segment_index=1,
    )
    req = ReadContextToolArguments(cursor=token)
    assert req.cursor == token


def test_plan_model_validate_rejects_unknown_dependencies():
    with pytest.raises(ValueError, match="Unknown dependency"):
        DeepResearchPlanProposal(
            objective="Research",
            success_criteria=["Done"],
            assumptions=[],
            constraints=[],
            plan_repair_warnings=[],
            todos=[
                DeepResearchTodoProposal(
                    id="todo-1",
                    title="First",
                    description="x",
                    completion_criteria="x",
                    dependency_ids=[],
                    priority=50,
                    required=True,
                    evidence_expectations=[],
                    requires_thread_capture=False,
                    profile_id=SubagentProfileId.DOCUMENT,
                ),
                DeepResearchTodoProposal(
                    id="todo-12",
                    title="Second",
                    description="y",
                    completion_criteria="y",
                    dependency_ids=["todo-5"],
                    priority=50,
                    required=True,
                    evidence_expectations=[],
                    requires_thread_capture=False,
                    profile_id=SubagentProfileId.DOCUMENT,
                ),
            ],
        )
