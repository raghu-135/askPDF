"""Static guard: undefined names (F821) in Python runtime packages."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(os.environ.get("ASKPDF_REPO_DIR", Path(__file__).resolve().parents[2])).resolve()
CHECKER = REPO_ROOT / "scripts" / "check_python_undefined_names.py"


def test_python_packages_have_no_undefined_names():
    assert CHECKER.is_file(), f"missing checker script: {CHECKER}"
    completed = subprocess.run(
        [sys.executable, str(CHECKER)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        "Undefined-name guard failed:\n"
        f"{completed.stdout}\n{completed.stderr}"
    )