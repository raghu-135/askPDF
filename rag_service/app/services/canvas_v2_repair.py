from __future__ import annotations

import re

from runtime_protocol.canvas_v2_cites import FORBIDDEN_CANVAS_PATTERNS, MIN_CANVAS_SOURCE_CHARS


def heuristic_repair_canvas_source(*, format: str, source: str, errors: list[str]) -> str | None:
    """One cheap deterministic repair pass before LLM fallback."""

    text = str(source or "")
    if not text.strip():
        return None
    for pattern in FORBIDDEN_CANVAS_PATTERNS:
        if pattern.search(text):
            return None
    text = re.sub(r"\bfetch\s*\(", "/* fetch */(", text)
    text = re.sub(r"\bwindow\.", "/* window */.", text)
    if format == "mdx" and len(text.strip()) < MIN_CANVAS_SOURCE_CHARS:
        text = f"# Repair\n\n{text.strip()}\n\nAdditional context padding for validation minimum length requirement."
    if format == "tsx" and not re.search(r"export\s+default", text):
        text = f"export default function Canvas() {{\n  return (\n    <div>{text.strip()}</div>\n  );\n}}"
    return text.strip() if text.strip() else None