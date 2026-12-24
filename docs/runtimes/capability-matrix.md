# Runtime capability matrix

The control plane remains authoritative for product records while framework
execution is owned by the selected external runtime.

| Behavior | Product/runtime owner | Persisted compatibility |
| --- | --- | --- |
| Start and terminal success | AgentRunService and selected runtime | AgentRun, ChatTurn, workflow/version IDs |
| Stream ordering and terminal event | Event sink and runtime API | Event IDs and trace payload |
| Clarification | Product projection and runtime | Clarification turn and continuation cleanup |
| Human interrupt | Product projection and runtime | pending_interrupt_json and opaque binding |
| Resume | Product service through runtime adapter | Same run ID and opaque binding |
| Cancellation | Product service and runtime | Cancelled status and cleanup behavior |
| Deep-research tasks | Task repository and selected runtime | Task/run/todo/artifact linkage |
| Plan review (editable plan before todos) | Product interrupt + LangGraph HITL gate; Hermes unsupported | `pending_interrupt_json`, plan revisions, `current_plan` |
| Browser access (`browser_access_mode`) | Product freeze + MCP admission; LangGraph `browser_researcher`; Hermes native browser MCP | Frozen task/run `browser_access_mode`; derived `use_browser_access` |
| Capture page to thread PDF | `browser_save_to_thread` via browser-capture; product file processing | File `source_type=browser`, thread association, parse/index jobs |
| Runtime failures | Runtime adapter and API | Typed error payload and terminal state |
| Trace persistence/redaction | Trace recorder and product projection | debug_trace_json and trace references |
| Checkpoint pruning | Runtime administration | Paused checkpoints retained |
| Workflow compatibility | Workflow store and thread services | Stable IDs, versions, settings, fork metadata |
| MCP behavior | MCP adapters and tool contracts | Tool names and context propagation |
| Research canvases | Product CanvasService; runtimes call `research_canvas` when `research_canvas_publish` is admitted (`publish_canvas` MCP alias) | v2 `research_canvas` artifacts, task `research_canvases`, ChatTurn `canvas_ref` |

Capability responses are deployment-specific, definition-specific, and
run-state-specific. Never infer support from a shared endpoint name alone.
Hermes advertises unsupported **run.\*** verbs explicitly in `/v1/capabilities`;
callers that need steer, follow-up, resume, or checkpoint cleanup must use
LangGraph or the product task surface instead.
