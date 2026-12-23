# Deep Research canvas v2

Phase 2 replaces JSON slot canvases (`canvas_spec_v1`) with agent-authored **MDX** or **TSX**
compiled against a fixed **askPDF canvas kit**, rendered in a **sandboxed iframe** with validated
`<Cite id="src_…"/>` resolution. Phase 1 reliability work (`read_context` page mode, plan repair,
canvas gate) remains on `main` ([PR #139](https://github.com/raghu-135/askPDF/pull/139)).

## Authoring

| Format | Default | Audience |
| --- | --- | --- |
| `mdx` | Yes (`ASKPDF_CANVAS_FORMAT=mdx`) | Free / general models ([format research](research/canvas-format-for-free-models.md)) |
| `tsx` | Thread override | Coder / frontier routes |

Thread setting `canvas_format` (`mdx` \| `tsx`) overrides `.env`; new threads inherit the env default.
No per-model setting.

Agents use the **`research_canvas`** MCP tool (`publish_canvas` is a **current
alias** for the same handler; not a v1 converter):

| Operation | Purpose |
| --- | --- |
| `create` | New canvas id + first version |
| `rewrite` | Replace full source |
| `str_replace` | Exact-once substring edit |
| `view` | Read current source + metadata (no write) |

Versions share a logical canvas id; persistence uses `supersedes_id` like v1.

LangGraph synthesis and Hermes task runs both receive the same prefetched `visual_assets` section (from shared document visual inspection) when canvas emit tools are admitted, so `<PdfFigure documentId assetId />` tags use real ids from `inspect_document`.

## Validation and repair

One shared validator for MDX and TSX (forbidden network, allowlisted components/imports, minimum
substance, cite ids ⊆ thread allowlist). On failure:

1. One automatic repair pass in the same format (same LLM call budget as product repair).
2. If TSX still fails → structural fallback to MDX.
3. If MDX still fails → persist nothing; tool returns a contained error.

`<Cite>` ids are **validated and resolved** against real thread sources (`src_*`, document locators,
web/memory/conversation ids)—not assembled by the old claim/slot compiler.

## Rendering

Sandboxed iframe per [rendering research](research/canvas-rendering-sandbox.md):

- `sandbox="allow-scripts"` without `allow-same-origin`
- Inner CSP `connect-src 'none'`; prebundled React + kit (no CDN)
- Typed `postMessage` for citation navigation to the PDF workbench
- Per-section error boundaries; parent shows a contained card on total failure

**No** in-app Shadow DOM rendering of model output.

## Legacy v1

Stored `schema_version: 1` canvases return `unsupported_canvas` from the API. There is no
converter and no legacy block renderer in the workbench.

## MCP / workflows

Deep Research and Hermes synthesis nodes bind **`research_canvas`** when
`research_canvas_publish` (or successor contract id) is admitted. Layout skills and
`canvas_draft` / slot pipeline are removed.

Human approval: `hitl_canvas_publish` applies to `research_canvas` at the MCP boundary when enabled.

## References

- [canvas-rendering-sandbox.md](research/canvas-rendering-sandbox.md) — iframe spike (PR #140)
- [canvas-format-for-free-models.md](research/canvas-format-for-free-models.md) — MDX vs TSX (PR #141)
- [research-canvases.md](research-canvases.md) — canonical v2 persistence, API GET statuses, and workbench behavior