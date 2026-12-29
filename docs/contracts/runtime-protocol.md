# Runtime protocol

runtime_protocol is the only shared Python package between the control plane
and external runtimes. It is dependency-neutral and independently installed by
each service image.

It defines:

- runtime requests and results
- event envelopes and terminal semantics
- typed runtime errors
- authentication parsing
- shared LLM server URL and optional API key
- tool contracts and approval context
- continuation bindings
- task results and evidence
- transport and validation helpers

## Task evidence manifest

Production persists `task_evidence_manifest` as content-bearing `tool_output` rows (and
`context_summary` when compacted). Citeable source metadata lives under
`source_refs.sources`; tool names live in `provenance`. Do not scan raw rows for
document-evidence gates, citation labels, grounding, or delivery gaps.

Use the shared helpers in `runtime_protocol/evidence_manifest.py`:

| Entry point | Use when |
| --- | --- |
| `content_bearing_manifest_entries` | Hash-checked artifact bodies for synthesis |
| `manifest_entries_for_grounding` | Canvas grounding, citation menus, cite-id catalogs |
| `manifest_rows_for_evidence_semantics` | Document-evidence detection over persist-shaped rows |
| `manifest_has_document_evidence` | Boolean document proof (gaps, grounding evaluator, delivery) |
| `manifest_citation_id_set` | Lowercase cite ids for critic prompts and publish checks |

Persist-shaped rows must use `kind: "tool_output"` with `source_refs` (or explicit
`kind: "retrieval_source"` entries emitted by flattening). Kind-less flat rows with
only top-level `source_id` are not a supported manifest shape.

The control plane uses HTTP/SSE adapters to communicate with LangGraph and
Hermes. Framework-specific identifiers remain inside the owning runtime.
Product records store only opaque runtime bindings.

The protocol is strictly validated and JSON-oriented. It currently has no
protocol-version negotiation, so changes require coordinated updates to the
control plane, runtime adapters, and runtime services.

Task product-owned review operations include `task.result_review.respond`,
`task.budget_review.respond`, and `task.plan_review.respond` (capability
semantics `product_task_plan_review`). Plan review uses the same opaque
continuation binding and same-run resume contract as other LangGraph HITL gates;
Hermes advertises `task.plan_review.respond` as unsupported.

`runtime_protocol.permission_modes.resolve_browser_access_mode` reads the
explicit `browser_access_mode` (`off` / `ask` / `on`) from the request,
permissions, or frozen config. Missing or unknown values fail closed with
`task_configuration_invalid`. Delegate inheritance copies
`browser_access_mode` and sets `use_browser_access` from that resolved mode.
Task and run permissions freeze `browser_access_mode` for MCP admission.

## Pending interrupt taxonomy

`runtime_protocol/interrupt_contract.py` is the shared source of truth for
`pending_interrupt` payloads across runtimes, product persistence, and the UI.

Required fields: `interrupt_id`, `type`, `kind` (`approval` | `interrupt` |
`pause`), `response_operation`, non-empty `allowed_actions`, `resume_version`
(integer `>= 1`, no default), and `status`.

Legal `(type, response_operation)` pairs:

| type | response_operation |
| --- | --- |
| `tool_approval` | `run.resume` or `run.approval.respond` |
| `task_pause` | `run.resume` |
| `plan_review` | `task.plan_review.respond` |
| `budget_review` | `task.budget_review.respond` |
| `incomplete_result_review` | `task.result_review.respond` |
| LangGraph HITL types (`human_review`, `option_review`, `final_answer_review`, `hitl_gate`, `approval`, `plan_approval`) | `run.resume` |

Unknown `type` values or illegal `(type, response_operation)` pairs fail closed; there is no
fallback that assumes LangGraph `run.resume`.

Missing fields, unknown operations, or illegal pairs fail closed:
`interrupt_contract_invalid` or `interrupt_response_operation_invalid`.
`normalize_pending_interrupt_payload` in the product layer enforces the contract
before JSON persistence. Delegated-child projection requires the child interrupt
`type` and `response_operation`; it does not invent defaults.

Related source:

- runtime_protocol/
- rag_service/app/runtime/
- langgraph_runtime/api.py
- hermes_runtime/api.py
