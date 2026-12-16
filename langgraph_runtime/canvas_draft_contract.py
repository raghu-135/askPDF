"""Agent-facing research_canvas create shape (no rag_service import)."""

RESEARCH_CANVAS_CREATE_HINT = (
    "research_canvas create: title, source (MDX or TSX per thread canvas_format), "
    "optional format override, allowed_cite_ids and citation_catalog for <Cite id=\"src_…\"/>. "
    "Copy cite ids exactly from the Citation menu. "
    "Optional supersedes_id only when superseding a canvas id from Current canvases on this thread."
)

# Legacy name used by tests importing CANVAS_PUBLISH_DRAFT_HINT
CANVAS_PUBLISH_DRAFT_HINT = RESEARCH_CANVAS_CREATE_HINT