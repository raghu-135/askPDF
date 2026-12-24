# Data model

## Ownership model

PostgreSQL is the authoritative product store. Weaviate and runtime databases
are derived or service-owned stores.

## Core product entities

- Project: name, description, embedding model, settings, and activity.
- Thread: project membership, immutable embedding model, chat settings,
  metadata, and denormalized statistics.
- File: content-addressed object metadata, processing state, parsed output,
  and `source_type` (`pdf` or `browser`). Browser captures store
  `source_type=browser` and indexing metadata `source_kind=browser_capture`
  with the captured URL and title.
- ThreadFile: thread/file association and thread-specific annotations.
- ProjectFile: project-level knowledge association.
- ChatTurn: one persisted interaction whose variable content is stored in JSONB.
- AgentTaskArtifact: durable content-addressed objects, including task reports
  and chat-native research canvases (`research_canvas`,
  `application/vnd.askpdf.canvas+json`). Chat-only canvases are thread-owned
  (`thread_id` set, `task_id` optional). Agent publishes may store
  `agent_run_id` so ChatTurn can surface `canvas_ref`. See
  [Research canvases](research-canvases.md).

Files and associations remain separate because one file can be reused across
threads and projects. Annotations are association-specific, not globally
attached to the file.

## Agent entities

- AgentWorkflow: executable definition, framework, builder, version, and spec.
- AgentRun: one frozen workflow execution and opaque runtime binding.
- AgentRunEvent: canonical framework-neutral event journal.
- ToolInvocation: invocation identity, argument hash, status, and result.
- ToolApprovalDecision: durable approval bound to a run, tool, invocation, and scope.
- AgentTask: durable user-facing long-running task. Frozen `config_json`
  includes `browser_access_mode` (`off` / `ask` / `on`), derived
  `use_browser_access` (`mode != off`), `web_search_mode`, and
  `enabled_profiles`. LangGraph Deep Research profiles include
  `browser_researcher` when the frozen browser mode is `ask` or `on`.
  Hermes task configuration stores the same frozen browser mode; Hermes
  profiles remain `document_researcher`, `memory_researcher`, and
  `evidence_critic`.
- AgentTaskTurn: post-accept follow-up instruction on a completed task (sequence,
  optional canvas lineage head, linked run metadata, idempotency). Distinct from
  result-review `retry_with_input`, which remains on `result_review_context`.
- Task plan revisions (`initial`, `bounded_replan`, `course_correction`,
  `user_edit`, `user_revise`), todos, subagent, artifact, event, command, and
  runtime-delta records. Plan review exposes `review_status` on the current plan
  projection while an interrupt is pending.

The SQLModel source is rag_service/app/db/models_sqlmodel.py. Product migrations
are under rag_service/alembic/versions/.

## Memory and vectors

Memory records support user, project, and thread scopes, review state,
overrides, indexing state, and source references. Effective memories are
materialized into model-specific Weaviate collections.

Document, chat, web-search, and memory vectors are separated by embedding model
to prevent dimension/model mismatches. Chunk packing for remote models uses the
matching local Hugging Face tokenizer from the embedding tokenizer registry.

## Runtime persistence

LangGraph checkpoint tables and runtime execution journals belong to
langgraph-runtime. The control plane stores only opaque runtime bindings and
product projections. It must not query or mutate runtime tables directly.

## Migration rules

- Add an Alembic migration for every database schema or persisted-data change.
- Keep relational columns for identity, ownership, ordering, joins, and cleanup.
- Use JSONB for flexible payloads that are not query-critical.
- Preserve cascade and restrictive foreign-key behavior.
- Keep product and runtime migration graphs independent.

The historical schema notes are preserved in the implementation model and
migration history; this page is the current conceptual contract.
