# API overview

The control-plane routers are mounted under /api in rag_service/main.py.
FastAPI’s generated OpenAPI schema is the detailed request/response reference;
this page documents the stable endpoint groups and important behavior.

## Endpoint groups

| Group | Examples |
| --- | --- |
| Projects | GET/POST /api/projects, clone, lifecycle, project threads |
| Threads | GET/POST /api/threads, fork, settings, indexing status, embeddings projection |
| Files | upload, attach, download, parse status, chunks inspection, delete, annotations |
| Chat | POST /api/threads/{thread_id}/chat |
| Canvases | POST/GET /api/threads/{thread_id}/canvases |
| Memories | scoped search, review, delete, retry indexing |
| Memory manager | plans, apply, reviews, continuation, status |
| Workflows | catalog, validation, source, save, delete |
| Agent runtimes | GET /api/agent-runtimes, runtime and workflow capabilities |
| Agent runs | events, state, pending interrupts, `POST .../resume` (dispatches by `response_operation`), cancel |
| Prompt preview | GET /api/threads/prompt-tools, POST /api/threads/prompt-preview |
| Agent tasks | create, commands, todos, runs, artifacts, evidence, reviews |
| Models | model list and chat/embedding health |
| Tools | tool contract discovery |
| Operations | /health, /ready |

## Embeddings projection

GET /api/threads/{thread_id}/embeddings-projection returns 3D-projected
embeddings from documents, chat memory, web search, and durable memory, along
with sequential and semantic similarity edges for the thread workspace viewer.
Optional query parameters: `file_hash`, `source_kind`, `source_family`
(`all`, `documents`, `chat`, `web_search`, `memory`; default `all`), and
`limit` (default 300, max 1000).

The implementation is in rag_service/app/api/threads.py.

## Chat

POST /api/threads/{thread_id}/chat accepts a ThreadChatRequest containing the
question, LLM model, web-search/reranker settings, `browser_access_mode`
(`off` / `ask` / `on`, default `off`), context window, replanning, prompt
overrides, and client locale/time metadata. `browser_access_mode` is the
authoritative browser permission for the run.

Without an Accept: text/event-stream header, the endpoint returns a completed
product projection. With that header, it returns text/event-stream events with
heartbeats, canonical run events, and a terminal result.

The implementation is in rag_service/app/api/messages.py.

## Research canvases

POST /api/threads/{thread_id}/canvases accepts only **`schema_version: 2`**
(MDX or TSX `source`, `compiled_script`, `citations`). Other versions return HTTP
400 `{ "code": "invalid_canvas", ... }`. Stored payloads are persisted as
`research_canvas` artifacts. GET lists current canvases (`current_only` defaults
true); GET by id returns one document with `status` `ok`, `invalid_canvas`, or
`unsupported_canvas` (legacy v1 bytes: `spec: null`). Chat responses may include
`canvas_ref` on the assistant turn. Revisions use `supersedes_id`.

Agent MCP emit, admission (`research_canvas_publish`), and the v2 sandboxed
workbench tab are documented in [Research canvases](research-canvases.md).

The routers are rag_service/app/api/canvases.py and the `canvas_ref` projection
in rag_service/app/api/messages.py.

## Long-running tasks

Task creation and mutating commands require Idempotency-Key. Task reads are
scoped by task, thread, and current principal. Commands include start, pause,
resume, cancel, and retry. Task events, artifacts, evidence, timelines, and
reviews are separate read/write surfaces.

`POST /api/threads/{thread_id}/agent-tasks` freezes `browser_access_mode`
(`off` / `ask` / `on`, default `off`) on the task configuration. Missing or
unknown frozen values mark the task contract invalid
(`task_configuration_invalid`). When the mode is `ask` or `on`, create also
requires the selected definition to admit browser tools; otherwise the API
returns `409 agent_definition_browser_unavailable`. LangGraph Deep Research
enables profile `browser_researcher` for `ask` or `on` and rejects that
profile when the mode is `off`. Hermes uses the same frozen mode to admit
native askPDF browser MCP tools.

Task GET/list payloads include **`research_canvases`**: published v2 canvas refs
(`id`, `title`, `run_id`, `attempt`, `created_at`, `is_current_on_thread`,
`chat_turn_id`, `supersedes_id`). Run-scoped reads may also surface
`run_research_canvases`. Dedicated listing:
`GET /api/agent-tasks/{task_id}/research-canvases`.

Completed tasks accept **post-accept follow-up turns** via
`POST /api/agent-tasks/{task_id}/turns?thread_id=...` with header
`Idempotency-Key` and body `{ expected_version, instruction, canvas_id?,
section_title?, excerpt? }`. The task reopens (`completed` → `queued`), records an
`agent_task_turns` row, and starts a linked run from the frozen configuration snapshot.
While `status=awaiting_approval`, clients must use the matching product-owned
review endpoint (`result-review`, `budget-review`, or `plan-review` responses);
`POST /turns` returns `409 task_turn_review_pending`.

`POST /api/agent-tasks/{task_id}/plan-review/responses?thread_id=...` requires
header `Idempotency-Key` and body `AgentTaskPlanReviewRequest`
(`decision`: `accept`, `accept_edited`, or `revise`; `plan` required for
`accept_edited`; non-empty `guidance` for `revise`). Success:
`{ task, duplicate }`. Typical errors: `plan_review_not_pending`,
`plan_review_identity_mismatch`, `plan_review_already_resolved`,
`task_version_conflict`, `plan_revision_budget_exhausted`,
`plan_completed_todo_changed`, `plan_invalid`, and capability-disabled
`task.plan_review.respond` on Hermes or when no plan review is pending.

Task GET/list may include `current_plan` (`revision`, `reason`, objective fields,
`todos`, `content_hash`, `review_status`=`proposed`|`accepted`) for the plan
editor; the compact `pending_interrupt` carries only revision metadata.

For result review, use `POST /api/agent-tasks/{task_id}/result-review/responses`
(`retry_with_input`) instead of `POST /turns`. Whitespace-only
`instruction` returns `422` (schema validation). `section_title` or `excerpt`
without `canvas_id` returns `400 task_turn_canvas_required`. Other admission
failures return `409`, including `task_turn_not_completed`,
`task_turn_terminal_or_unstarted`, `task_turn_canvas_invalid`, and
`task_turn_canvas_mismatch`.

The implementation is in rag_service/app/api/agent_tasks.py.

## Runtime APIs

The LangGraph runtime exposes authenticated /v1 endpoints for starting runs,
streaming events, resuming, cancellation, pause, inspection, dependencies,
and cleanup. These APIs are service-to-service contracts, not browser APIs.

See [Runtime protocol](contracts/runtime-protocol.md) and
[LangGraph runtime](runtimes/langgraph.md).

## Internal APIs

The control plane mounts internal MCP and Hermes-MCP surfaces. They are not
public application endpoints and require runtime execution credentials at their
own boundary. Workflow-builder test-run and catalog routes under
`/internal/agent-workflows` are similarly not browser APIs.

When adding an endpoint:

1. Define explicit Pydantic request/response models.
2. Enforce resource ownership where applicable.
3. Keep business logic in a service/repository rather than the router.
4. Add idempotency for retriable mutations.
5. Add API and failure-path coverage to the test inventory.
