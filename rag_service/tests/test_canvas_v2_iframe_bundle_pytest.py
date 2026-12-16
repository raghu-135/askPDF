import re
from pathlib import Path

import pytest

from app.services.canvas_v2_compile import compile_canvas_iframe_script


def _repo_root() -> Path:
    import os

    configured = os.environ.get("ASKPDF_REPO_DIR")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2]


_REPO = _repo_root()
_RUNTIME = _REPO / "frontend" / "public" / "canvas-sandbox" / "runtime.js"
_BOOT_PATH = _REPO / "frontend" / "src" / "components" / "canvas" / "CanvasSandboxFrame.tsx"

_FORBIDDEN = [
    re.compile(r"\beval\s*\("),
    re.compile(r"\bnew\s+Function\b"),
    re.compile(r"@mdx-js/mdx"),
    re.compile(r"\bsucrase\b"),
    re.compile(r"\bevaluateSync\b"),
]


def test_iframe_runtime_js_has_no_eval_or_compilers():
    assert _RUNTIME.is_file(), "rebuild canvas kit: scripts/build-canvas-kit.sh"
    text = _RUNTIME.read_text(encoding="utf-8")
    for pattern in _FORBIDDEN:
        assert not pattern.search(text), f"forbidden in runtime.js: {pattern.pattern}"


def test_canvas_boot_path_does_not_mount_source_for_compile():
    assert _BOOT_PATH.is_file()
    text = _BOOT_PATH.read_text(encoding="utf-8")
    assert "compiled_script" in text
    assert ".mount(" not in text
    for pattern in _FORBIDDEN:
        assert not pattern.search(text), f"forbidden in CanvasSandboxFrame boot path: {pattern.pattern}"


_PADDING = " ".join(["word"] * 12)


def test_server_compile_script_is_csp_safe_for_mdx_and_tsx():
    mdx = (
        f"# Findings\n\nEvidence supports the benchmark claim with enough detail. {_PADDING}\n"
        '<Cite id="src_doc_a" />\n'
    )
    tsx = f"""import React from 'react';
import {{ Cite }} from '@askpdf/kit';

export default function Canvas() {{
  return (
    <article>
      <h1>Findings</h1>
      <p>Evidence summary with enough characters for validation. {_PADDING}</p>
      <Cite id="src_doc_a" />
    </article>
  );
}}
"""
    for fmt, source in (("mdx", mdx), ("tsx", tsx)):
        result = compile_canvas_iframe_script(format=fmt, source=source)
        assert result.ok, result.error
        script = result.compiled_script or ""
        for pattern in _FORBIDDEN:
            assert not pattern.search(script), f"{fmt} boot script: {pattern.pattern}"