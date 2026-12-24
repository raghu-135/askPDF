# LangGraph runtime

askPDF uses a strict external LangGraph execution boundary. The control plane
does not import LangGraph execution code or access runtime persistence.

## Responsibilities

langgraph-runtime owns:

- workflow validation and compilation
- graph and Deep Agent execution
- framework interrupts (emitted with full pending-interrupt contract fields;
  LangGraph HITL types continue through `run.resume` when legal)
- Postgres checkpoints
- execution leases and event journals
- dependency discovery
- opaque continuation bindings
- runtime recovery and checkpoint administration

The product control plane owns user authorization, product workflow records,
task lifecycle, budgets, artifacts, tool policy, and trace projection.

When a workflow admits `research_canvas_publish`, answer and synthesis nodes
may call **`research_canvas`** (MCP alias **`publish_canvas`**) once the evidence
pass is done. Retrieval workers do not. Synthesis passes v2 `create` / `rewrite`
arguments (`title`, `source`, optional `format`, citation catalog) to MCP; there
is no `canvas_spec_v1` conversion path. See [Research canvases](../research-canvases.md).

Deep Research builtin graphs pause at `task_plan_review_gate` after
`deep_task_planner` and before `deep_task_scheduler`. The product layer
projects a `plan_review` interrupt with `task.plan_review.respond`; accept,
edited accept, and revise resume the same run through the opaque binding.

Deep Research profile `browser_researcher` is enabled when frozen
`browser_access_mode` is `ask` or `on`. The planner may emit that profile
for interactive browsing, workbench pages, or a durable page capture saved
to the thread. Permitted tools are `browser_navigate`, `browser_snapshot`,
`browser_act`, `browser_read`, and `browser_save_to_thread`. When the mode
is `off`, those tools are withheld and ready `browser_researcher` todos are
blocked with `browser_access_disabled_for_task`. The scheduler dispatches at
most one `browser_researcher` todo at a time. Successful
`browser_save_to_thread` results append captured PDFs to
`task_run_thread_documents` for later document research.

Canvas synthesis nodes call the shared document visual prefetch wrapper
(`langgraph_runtime/workflows/canvas_document_visuals.py`); inspect failures
are recorded on `document_visual_inspection` and surfaced as structured delivery
gaps (same contract as Hermes).

## Configuration

Production runtime deployments require:

- ASKPDF_AGENT_CHECKPOINTER=postgres
- AGENT_CHECKPOINT_DATABASE_URL
- AGENT_RUNTIME_EXECUTION_DATABASE_URL
- LANGGRAPH_RUNTIME_BINDING_SECRET

Runtime-only credentials must not be supplied to the control-plane container.
The runtime fails closed when durable checkpoint storage or required migration
tables are unavailable. The default Compose file does not publish the
LangGraph HTTP port on the host.

## HTTP/SSE behavior

The runtime provides authenticated /v1 endpoints for:

- run start
- event streaming and replay
- resume and continuation
- cancellation and pause
- state inspection
- dependency status
- cleanup and administration

The control-plane HTTP adapter reconnects to the durable events endpoint after
bounded SSE failures. Runtime operations use idempotency identifiers and
request fingerprints. Identical retries replay stored results; reused
identifiers with different input are conflicts.

## Recovery

The runtime journal reclaims expired leases and replays events by cursor. The
control plane deduplicates canonical runtime events and task deltas. Uncertain
product outcomes are resolved through the remote inspect endpoint rather than
by querying runtime tables.

Checkpoint deletion is performed from the LangGraph runtime image:

    python -m langgraph_runtime.admin --delete-thread ID --dry-run
    python -m langgraph_runtime.admin --delete-thread ID --confirm

The protocol deliberately does not expose raw checkpoint identifiers.
