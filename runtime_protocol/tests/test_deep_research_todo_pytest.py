from runtime_protocol.deep_research_todo import (
    BROWSER_RESEARCHER_PROFILE_ID,
    DEFAULT_BROWSER_REQUIRES_THREAD_CAPTURE,
    todo_requires_thread_capture,
)


def test_browser_profile_constants():
    assert BROWSER_RESEARCHER_PROFILE_ID == "browser_researcher"
    assert DEFAULT_BROWSER_REQUIRES_THREAD_CAPTURE is False


def test_todo_requires_thread_capture_strict_boolean():
    assert todo_requires_thread_capture({"requires_thread_capture": True}) is True
    assert todo_requires_thread_capture({"requires_thread_capture": False}) is False
    assert todo_requires_thread_capture({}) is False
    assert todo_requires_thread_capture({"requires_thread_capture": "yes"}) is False