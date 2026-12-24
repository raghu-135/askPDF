# Hermes runtime

Hermes is a separate runtime gateway around a pinned upstream
NousResearch/hermes-agent revision. `HERMES_UPSTREAM_REVISION` in `.env`
(and `.env.example`) is the source of truth; `docker-compose.yml` builds
from that SHA and must stay synchronized with the adapter contract.

## Responsibilities

hermes-runtime owns upstream Hermes execution, managed profiles, native event
delivery, native approval integration, and its execution store. The askPDF
adapter translates product workflow definitions and runtime events into the
shared runtime_protocol contract.

Hermes definitions resolve into deterministic managed profiles containing MCP
and tool policy, model/provider policy, skills, memory, delegation, and limits.
Credentials are environment-owned and must not appear in definitions.

Frozen `browser_access_mode` (`off` / `ask` / `on`) is required on the
resolved config. Missing or unknown values fail closed with
`task_configuration_invalid`. When the mode is `ask` or `on`, profile resolve
admits the native askPDF browser MCP tools `browser_navigate`,
`browser_snapshot`, `browser_act`, `browser_read`, and
`browser_save_to_thread`. Hermes Deep Research task policy uses
`document_researcher`, `memory_researcher`, and `evidence_critic`. Browser
work runs through those native MCP tools on the Hermes profile. Capture-to-thread
uses `browser_save_to_thread` and the shared PDF ingest path.

When any current canvas emit id is admitted (`research_canvas`,
`research_canvas_publish`, or `publish_canvas`), profile resolve appends the
shared **canvas v2 authoring** prompt (`canvas_v2_authoring.md`) to instructions.
The control plane runs the same shared **document visual prefetch** as LangGraph
before the run starts (via `inspect_document` when admitted) and injects
`visual_assets` guidance into the Hermes request input. Inspect failures become
structured delivery gaps on result review; they do not block the run silently.
Hermes binds the
**`research_canvas`** MCP tool (alias `publish_canvas`). See
[Research canvases](../research-canvases.md).

## Capabilities and limitations

Hermes supports execution, event streaming, native approvals (`run.approval.respond`),
and cooperative cancellation. Pending interrupts use the same contract as LangGraph
(product layer may rewrite types but not omit required fields). `GET /v1/capabilities` marks these **run** verbs unsupported
(`runtime_capability_unsupported`): `run.cleanup`, `run.resume`,
`run.steer_live`, `run.update_state`, `run.send_followup`,
`run.interrupt_with_input`. There is no active-run course correction or general
pause/resume surface.

The product capability gate must be consulted before exposing or invoking an
operation. See [Capability matrix](capability-matrix.md).

Hermes does not emit product plan revisions and does not support same-run resume;
`task.plan_review.respond` stays disabled with `runtime_capability_unsupported`.
The UI must not show an editable Deep Research plan panel for Hermes tasks.

## Storage and scaling

The bundled gateway uses a file-backed atomic journal and is intentionally
single-worker/single-replica. Do not horizontally scale it without replacing
the journal with a shared transactional store and adding retention policy.

## Configuration

When enabled, configure distinct values for:

- HERMES_RUNTIME_TOKEN
- HERMES_API_TOKEN
- MCP_EXECUTION_CONTEXT_SECRET
- OPENAI_API_KEY when the shared LLM server requires a Bearer token

Hermes uses the selected askPDF thread model and the existing
OpenAI-compatible LLM_API_URL. The gateway talks to that URL as Hermes'
`custom` provider (`OPENAI_BASE_URL`). Pinned Hermes requires
`HERMES_MODEL_CONTEXT_LENGTH` of at least 64000; that value is written into
`model.context_length` so a catalog listing of 32k cannot reject a larger
hosted model. Readiness verifies both the upstream service and
the configured MCP dependency.

## Security boundary

Runtime and upstream Hermes ports should remain on the private Compose network.
The model receives tool capability through the managed profile and does not
receive the MCP execution credential.
