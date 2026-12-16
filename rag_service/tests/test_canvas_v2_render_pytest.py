import json
import os
import subprocess
from pathlib import Path

import pytest

from app.services.canvas_v2_validator import validate_canvas_source


def _repo_root() -> Path:
    configured = os.environ.get("ASKPDF_REPO_DIR")
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2]


_REPO = _repo_root()
_RENDER_SCRIPT = _REPO / "scripts" / "canvas-v2-render.mjs"

_PADDING = " ".join(["word"] * 12)
_ALLOWED = {"src_doc_a"}

MDX_SAMPLE = (
    f"# Findings\n\nEvidence supports the benchmark claim with enough detail. {_PADDING}\n"
    '<Cite id="src_doc_a" />\n'
)

TSX_SAMPLE = f"""import React from 'react';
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


def _render(format: str, source: str) -> str:
    proc = subprocess.run(
        ["node", str(_RENDER_SCRIPT)],
        input=json.dumps({"format": format, "source": source}),
        capture_output=True,
        text=True,
        timeout=60,
        cwd=str(_REPO / "canvas-kit"),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(proc.stdout)
    assert data.get("ok"), data.get("error")
    return str(data["html"])


def test_validator_compile_mdx_and_render_cite():
    validation = validate_canvas_source(format="mdx", source=MDX_SAMPLE, allowed_cite_ids=_ALLOWED)
    assert validation.ok, validation.errors
    html = _render("mdx", MDX_SAMPLE)
    assert 'data-cite-id="src_doc_a"' in html
    assert "askpdf-cite" in html
    assert "<footer" not in html.lower()


def test_validator_compile_tsx_and_render_cite():
    validation = validate_canvas_source(format="tsx", source=TSX_SAMPLE, allowed_cite_ids=_ALLOWED)
    assert validation.ok, validation.errors
    html = _render("tsx", TSX_SAMPLE)
    assert 'data-cite-id="src_doc_a"' in html


def test_validator_rejects_invalid_tsx():
    broken = "export default function X() { return <p>unclosed"
    validation = validate_canvas_source(format="tsx", source=broken + ("x" * 80), allowed_cite_ids=_ALLOWED)
    assert not validation.ok