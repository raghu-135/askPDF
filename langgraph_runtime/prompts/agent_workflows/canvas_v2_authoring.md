## Research canvas (MDX/TSX)

Use `research_canvas` with `operation: create`, a clear `title`, and `source` in the thread canvas format (`mdx` or `tsx`).

- Include `<Cite id="…"/>` for every source-backed statement; ids must match the Citation menu.
- Prefer GFM markdown, math, mermaid diagrams, and **flat** kit components over raw HTML. Use `<Tab>` inside `<Tabs>`, not `<Tabs.Tab>`. Use `<Table columns={[...]} rows={[...]} />`, not `<Table.Body>` / `<Table.Row>`. Kit: `Table`, `Tabs`, `Tab`, `BarChart`, `LineChart`, `MetricCard`, `Badge`, `WebLink`, `Cite`, `Callout`, `WebLink`.
- `BarChart` / `LineChart` need data rows with string + numeric fields; set `xKey` / `yKey` (or `label` / `value`) explicitly when column names are unusual.
- For deep research, capture a full draft via the tool during synthesis; the orchestrator publishes it after evidence review.

Never invent cite ids. Never use legacy `layout` / `claims` JSON drafts.