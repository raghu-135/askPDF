"""CI image group definitions stay aligned with run_tests.sh compose requirements."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CI_COMMON = REPOSITORY_ROOT / "scripts" / "ci_common.sh"


def _group_tags(group: str) -> list[str]:
    script = f"""
set -euo pipefail
# shellcheck disable=SC1091
source "{CI_COMMON}"
askpdf_ci_apply_image_group "{group}"
printf '%s\\n' "${{ASKPDF_CI_IMAGE_TAGS[@]}}"
"""
    out = subprocess.check_output(["bash", "-c", script], text=True, cwd=REPOSITORY_ROOT)
    return [line for line in out.splitlines() if line.strip()]


def test_all_ci_images_is_superset_of_job_groups() -> None:
    all_tags = set(_group_tags("all"))
    for group in ("test-suite", "hermes-runtime"):
        assert set(_group_tags(group)) <= all_tags


def test_test_suite_group_matches_main_ci_job() -> None:
    tags = _group_tags("test-suite")
    assert "askpdf-test-runner:ci" in tags
    assert "askpdf-langgraph-runtime-tests" in tags
    assert "askpdf-runtime-control-plane" in tags
    assert "askpdf-hermes-gateway:ci" not in tags
    assert "askpdf-hermes-runtime:ci" not in tags


def test_hermes_runtime_group_matches_hermes_proof_job() -> None:
    tags = _group_tags("hermes-runtime")
    assert "askpdf-hermes-gateway:ci" in tags
    assert "askpdf-hermes-runtime:ci" in tags
    assert "askpdf-langgraph-runtime" in tags
    assert "askpdf-test-runner:ci" in tags
    assert "askpdf-langgraph-runtime-tests" not in tags
    assert "askpdf-runtime-control-plane" not in tags