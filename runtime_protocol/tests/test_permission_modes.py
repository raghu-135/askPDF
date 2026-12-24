import pytest

from runtime_protocol.permission_modes import derive_web_search_mode, resolve_browser_access_mode


def test_derive_web_search_mode_prefers_explicit_mode():
    assert derive_web_search_mode(web_search_mode="ask") == "ask"
    assert derive_web_search_mode(hitl_web_approval=True, use_web_search=True) == "ask"


def test_resolve_browser_access_mode_requires_explicit_mode():
    assert resolve_browser_access_mode(browser_access_mode="on") == "on"
    assert resolve_browser_access_mode(browser_access_mode="ask") == "ask"
    assert resolve_browser_access_mode(browser_access_mode="off") == "off"
    with pytest.raises(ValueError, match="task_configuration_invalid"):
        resolve_browser_access_mode()
    with pytest.raises(ValueError, match="task_configuration_invalid"):
        resolve_browser_access_mode(browser_access_mode="maybe")