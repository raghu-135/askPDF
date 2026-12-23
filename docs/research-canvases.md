# Research canvases

A research canvas is a durable, chat-native document published as **schema_version 2**: MDX or TSX `source`, a sandbox `compiled_script`, and a typed `citations` list (`cite_id`, locators). The workbench renders v2 canvases in a sandboxed iframe (`ResearchCanvasWorkspace`).

There is **no** v1 block schema, no server-side conversion from stored v1 payloads, and no quote-block resolution path. Legacy v1 bytes still in the store return `status: "unsupported_canvas"` on GET with `spec: null`.

## Persistence

Canvases are `research_canvas` artifacts (`application/vnd.askpdf.canvas+json`) in the shared content store. Models: `rag_service/app/models/canvas_v2.py` (spec), `rag_service/app/models/canvas_artifact.py` (create envelope and artifact kind).

`POST /api/threads/{thread_id}/canvases` accepts **only** `schema_version: 2`. Any other version (including missing version and `1`) returns HTTP 400 `{ "code": "invalid_canvas", ... }`.

GET/list use `runtime_protocol/canvas_payload.load_canvas_artifact_safe`:

| Stored payload | GET result |
| --- | --- |
| v2 parse ok | `status: "ok"`, `spec` populated |
| v2 parse fails | `status: "invalid_canvas"`, `spec: null` |
| missing `schema_version` | `status: "invalid_canvas"` |
| `schema_version` not 2 | `status: "unsupported_canvas"`, `spec: null` |

Revisions use `supersedes_id`. Quoted canvas ids in user messages load v2 rewrite baselines only (`runtime_protocol/canvas_revision_context.py`).

## Agent tools

The MCP tool id is **`research_canvas`** (`research_canvas_publish` in the tool registry). **`publish_canvas`** remains a **current alias** for the same handler — it is not a v1 payload converter.

Implementation: `rag_service/app/tools/research_canvas.py`, persistence in `rag_service/app/services/canvas_service.py`, API in `rag_service/app/api/canvases.py`.

Deep Research publishes may create a chat turn via `ensure_deep_task_canvas_chat_turn` when `run_id`, `task_id`, and the new canvas id are all present.

Before canvas synthesis, LangGraph and Hermes share `runtime_protocol/document_visual_inspection.py` to prefetch `inspect_document` `visual_assets` for admitted emit tools (`research_canvas`, `research_canvas_publish`, `publish_canvas`). Failed or unavailable inspect results are explicit delivery gaps on result review, not silent empty lists.

## Workbench

The Research canvas tab hosts the v2 iframe renderer. **Ask follow-up** posts `askpdf-canvas-followup` from the iframe; the parent attaches `canvas_id` and seeds the **visible** composer (chat or Deep Research) — not a hidden chat field behind the Deep Research panel.

## Human approval

Thread setting `hitl_canvas_publish` compiles an ASK policy for `research_canvas` at the MCP boundary. See [Tool approval](security/tool-approval.md).