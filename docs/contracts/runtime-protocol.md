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

Related source:

- runtime_protocol/
- rag_service/app/runtime/
- langgraph_runtime/api.py
- hermes_runtime/api.py
