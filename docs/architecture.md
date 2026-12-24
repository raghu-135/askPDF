# Architecture

## Service topology

    Browser
      ↓
    Next.js frontend
      ↓ /api/backend proxy and SSE
    FastAPI control plane (rag_service)
      ├── PostgreSQL
      ├── Weaviate
      ├── local/OpenAI-compatible model provider
      ├── browser-capture service
      ├── langgraph-runtime
      └── hermes-runtime

The Compose topology and service ports are defined in docker-compose.yml.
LangGraph and Hermes listen only on the Compose network. The control plane
is bound to localhost. Weaviate and PostgreSQL are published on the host in
the example file.

## Responsibilities

### Frontend

The frontend is a client-heavy Next.js application. The main workspace is
assembled in frontend/src/pages/index.tsx. Chat, thread/project navigation,
PDF viewing, memory management, workflow building, traces, research canvases
(v2 MDX/TSX in a sandboxed iframe via `ResearchCanvasWorkspace`), and
deep-research panels are implemented under frontend/src/components.

The frontend normally calls the Next server proxy at /api/backend. The proxy
forwards requests to the control plane and adds the server-side admin bearer
token.

### Control plane

rag_service owns product APIs, authentication, projects, threads, files,
parsing and indexing jobs, workflow definitions, task state, artifacts,
memories, MCP tool authorization, and product-facing run projections.

Document conversion, embedding materialization, and AgentTask workers run
inside the rag-service process. Runtimes call back into rag-service over
loopback HTTP MCP for tools.

The main application setup and router mounting are in rag_service/main.py.

### Agent runtimes

The external runtimes are accessed through runtime_protocol and HTTP/SSE
adapters. The control plane does not import LangGraph execution code or access
runtime checkpoint tables.

LangGraph owns graph validation, compilation, execution, checkpoints, runtime
leases, event journaling, and recovery. Hermes provides a separate gateway
with a smaller capability surface.

### Persistence

PostgreSQL is authoritative for product identity, relationships, settings,
messages, workflows, runs, tasks, approvals, artifacts, and memories.
Weaviate stores derived, model-specific retrieval vectors. Runtime databases
store execution/checkpoint state owned by their respective runtime.

## End-to-end data flow

### Document flow

    upload or browser capture
      → content store
      → parse and extract sentences/bounding boxes
      → persist metadata and processing status
      → embedding job
      → model-specific Weaviate collection
      → retrieval during chat or task execution

Interactive browsing uses the shared workbench browser (`browser-capture`).
`browser_access_mode` (`off` / `ask` / `on`) is frozen on the chat run or
AgentTask. `browser_save_to_thread` captures the active page as PDF, attaches
it to the thread with `source_type=browser`, and queues the same parse and
index path as an uploaded PDF. LangGraph Deep Research then records those
captures on `task_run_thread_documents` so later `document_researcher` todos
can search them. The capture service serializes workbench operations; a busy
session returns retryable `browser_session_busy`.

### Chat flow

The default chat preset is **Auto** (`auto_rag_agent`), an orchestrator workflow
that keeps the existing LangGraph presets in the picker. Auto loads a delegate
catalog from the same admission rules as `GET /api/agent-workflows`, may pause
on a plan-approval HITL gate for complex or long-running choices, and invokes
child runs through the internal control-plane endpoint
`POST /internal/agent-runs/delegate/sync` (parent MCP execution context, optional
`parent_run_id`, shared `pre_fetch_bundle`). Hermes and self-delegation are
excluded. Document-scope decline uses the canonical
"The attached documents do not address this question." string pending shared
`document_scope` module from PR #94.

    frontend chat request
      → control-plane embedding readiness check
      → thread settings and workflow resolution
      → normalized frozen AgentRun
      → prompt assembly (canvas v2 authoring only if `research_canvas_publish` is admitted)
      → LangGraph/Hermes adapter
      → retrieval MCP tools, then optional `research_canvas` from answer/synthesis
      → canonical runtime events
      → product ChatTurn projection (optional canvas_ref)
      → optional research_canvas artifact in the content store
      → JSON response or SSE stream

### Long-running task flow

    task creation with Idempotency-Key
      → durable AgentTask
      → task worker and AgentRun attempt
      → planner proposes a plan revision; product-owned plan review
        (`task.plan_review.respond`) gates execution before todos schedule
      → plans, todos, subagents, artifacts, events, and other reviews
      → runtime execution and recovery
      → final artifact
      → optional publication as a ChatTurn
      → when the user accepts the result, optional post-accept follow-ups via
        `agent_task_turns` and `POST /api/agent-tasks/{id}/turns` (linked run,
        frozen configuration; next `research_canvas` create supersedes the task head)

LangGraph Deep Research admits profile `browser_researcher` when frozen
`browser_access_mode` is `ask` or `on`. That profile may call
`browser_navigate`, `browser_snapshot`, `browser_act`, `browser_read`, and
`browser_save_to_thread`. The scheduler runs at most one `browser_researcher`
todo at a time. Hermes admits the same askPDF browser MCP tools on the
managed profile when the frozen mode is `ask` or `on`. Hermes task policy
keeps `document_researcher`, `memory_researcher`, and `evidence_critic`.

Document figure/table prefetch for canvas authoring is a shared
`runtime_protocol.document_visual_inspection` contract invoked by LangGraph
workflow nodes and by the control plane for Hermes `prepare_request`.

## Context engineering (prefetch vs workflow)

Run settings expose a **context window** and an **initial retrieval budget**
(context budget ratios from `.env` / thread overrides). Only `context_loader`
consumes that budget to build `pre_fetch_bundle`. Later LLM hops truncate via
each workflow’s `context_policy` and JIT tools, not per-message ratio sliders.

Auto orchestrator limits (`AUTO_*` in `.env`) default thread `auto_limits` for
`auto_rag_agent` (visits, interrupts, delegates per turn, plan approval). Child
delegations inherit the parent run’s context window and prefetch snapshot;
Debug Trace links parent `workflow_delegate` operations to child runs.

## Interrupt classification and Deep Research reload

Chat and Deep Research share `frontend/src/lib/interrupt-contract.ts` (backed by
`runtime_protocol/interrupt_contract.py`) to map `pending_interrupt.type` and
`response_operation` to UI panels and capability checks. Invalid contracts
disable actions. Deep Research open state is stored only in URL query params
(`thread`, `view=deep_research`, optional `task`); reload restores the thread,
panel, and task when the task belongs to the thread.

## Important boundaries

- Product APIs never expose framework checkpoint identifiers.
- Runtime bindings are opaque to the product.
- Tool approval is enforced at the MCP boundary, not inside individual tools.
- Built-in workflow definitions are seeded and refreshed by the control plane.
- Embedding model identity is part of the project/thread data contract.
- Remote embedding packing uses a locally cached tokenizer; unknown models
  are rejected rather than downloaded at query time.

Related implementation:

- rag_service/main.py
- rag_service/app/product_orchestration/
- rag_service/app/runtime/
- rag_service/config/embedding_models.json
- rag_service/app/services/embedding_model_catalog.py
- rag_service/scripts/download_embedding_tokenizers.py
- [Research canvases](research-canvases.md)
- runtime_protocol/
- langgraph_runtime/api.py
- hermes_runtime/api.py
