"""CI image group definitions stay aligned with run_tests.sh compose requirements."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def _repository_root() -> Path:
    for candidate in (
        os.environ.get("ASKPDF_REPO_DIR"),
        "/workspace",
    ):
        if not candidate:
            continue
        root = Path(candidate)
        if (root / "scripts" / "ci_common.sh").is_file():
            return root
    here = Path(__file__).resolve()
    # Host checkout: repo_root/rag_service/tests/...
    host_root = here.parents[2]
    if (host_root / "scripts" / "ci_common.sh").is_file():
        return host_root
    raise RuntimeError("cannot locate repository root for CI script tests")


REPOSITORY_ROOT = _repository_root()
CI_COMMON = REPOSITORY_ROOT / "scripts" / "ci_common.sh"
CI_RECLAIM_DISK = REPOSITORY_ROOT / "scripts" / "ci_reclaim_disk.sh"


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


def test_ci_reclaim_disk_never_prunes_all_images() -> None:
    script = CI_RECLAIM_DISK.read_text()
    forbidden = (
        "image prune -af",
        "image prune -a ",
        "image prune --all",
        "image prune -a --force",
    )
    for pattern in forbidden:
        assert pattern not in script, f"ci_reclaim_disk.sh must not use {pattern!r}"


def test_hermes_runtime_group_matches_hermes_proof_job() -> None:
    tags = _group_tags("hermes-runtime")
    assert "askpdf-hermes-gateway:ci" in tags
    assert "askpdf-hermes-runtime:ci" in tags
    assert "askpdf-langgraph-runtime" in tags
    assert "askpdf-test-runner:ci" in tags
    assert "askpdf-langgraph-runtime-tests" not in tags
    assert "askpdf-runtime-control-plane" not in tags