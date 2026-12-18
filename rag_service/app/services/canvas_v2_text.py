"""Text normalization for canvas v2 authoring."""

from __future__ import annotations

import html


def normalize_canvas_title(title: str) -> str:
    """Decode HTML entities and trim canvas titles for display and storage."""

    return html.unescape(str(title or "").strip())[:160]