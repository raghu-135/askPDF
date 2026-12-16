from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path


def _repo_root() -> Path:
    configured = os.environ.get("ASKPDF_REPO_DIR")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[3]


_REPO_ROOT = _repo_root()
_COMPILE_SCRIPT = _REPO_ROOT / "scripts" / "canvas-v2-compile.mjs"


@dataclass(frozen=True)
class CanvasCompileResult:
    ok: bool
    compiled_script: str | None = None
    error: str | None = None


def compile_canvas_iframe_script(*, format: str, source: str) -> CanvasCompileResult:
    if not _COMPILE_SCRIPT.is_file():
        raise RuntimeError(f"canvas compile script missing: {_COMPILE_SCRIPT}")
    payload = json.dumps({"format": format, "source": source or ""}, ensure_ascii=False)
    proc = subprocess.run(
        ["node", str(_COMPILE_SCRIPT)],
        input=payload,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(_REPO_ROOT / "canvas-kit"),
    )
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode not in (0, 1) or not stdout:
        raise RuntimeError(f"canvas compile failed: {stderr or proc.returncode or 'empty output'}")
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"canvas compile returned invalid json: {stderr or stdout}") from exc
    if not data.get("ok"):
        return CanvasCompileResult(ok=False, error=str(data.get("error") or "compile failed"))
    script = str(data.get("compiledScript") or "").strip()
    if not script:
        return CanvasCompileResult(ok=False, error="empty compiled script")
    return CanvasCompileResult(ok=True, compiled_script=script)