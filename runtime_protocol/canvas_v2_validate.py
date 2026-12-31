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
    return Path(__file__).resolve().parents[1]


_REPO_ROOT = _repo_root()
_VALIDATE_SCRIPT = _REPO_ROOT / "scripts" / "canvas-v2-validate.mjs"


@dataclass(frozen=True)
class CanvasValidationResult:
    ok: bool
    errors: list[str]
    warnings: list[str]
    cite_ids: list[str]


def validate_canvas_source(
    *,
    format: str,
    source: str,
    allowed_cite_ids: set[str],
) -> CanvasValidationResult:
    if not _VALIDATE_SCRIPT.is_file():
        raise RuntimeError(f"canvas validator script missing: {_VALIDATE_SCRIPT}")
    payload = json.dumps(
        {
            "format": format,
            "source": source or "",
            "allowedCiteIds": sorted({str(item).strip() for item in allowed_cite_ids if str(item).strip()}),
        },
        ensure_ascii=False,
    )
    proc = subprocess.run(
        ["node", str(_VALIDATE_SCRIPT)],
        input=payload,
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(_REPO_ROOT / "canvas-kit"),
    )
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode not in (0, 1) or not stdout:
        raise RuntimeError(f"canvas validator failed: {stderr or proc.returncode or 'empty output'}")
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"canvas validator returned invalid json: {stderr or stdout}") from exc
    errors = [str(item) for item in (data.get("errors") or []) if str(item).strip()]
    warnings = [str(item) for item in (data.get("warnings") or []) if str(item).strip()]
    cite_ids = [str(item) for item in (data.get("citeIds") or []) if str(item).strip()]
    return CanvasValidationResult(
        ok=bool(data.get("ok")),
        errors=errors,
        warnings=warnings,
        cite_ids=cite_ids,
    )
