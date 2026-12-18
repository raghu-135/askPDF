## Research canvas (MDX/TSX)

Author with the `research_canvas` tool only.

Author canvases with the `research_canvas` tool in the thread `canvas_format` (`mdx` preferred).

- **MDX**: Markdown with GitHub-flavored extensions (pipe tables, ~~strikethrough~~, task lists), `$inline$` and `$$display$$` math, fenced ` ```mermaid ` diagrams, and flat kit components (`Cite`, `Callout`, `Badge`, `Table` with `columns`/`rows`, `BarChart`, `LineChart`, `MetricCard`, `MetricGrid`, `Tabs` with `<Tab>`, `Collapsible`, `ComparisonView`, `Mermaid`, `WebLink`). Do not use compound tags like `<Tabs.Tab>` or `<Table.Body>`. No `import` statements. Markdown links to `https://…` are allowed.
- **TSX**: Default export one component; imports only from `react` (including named hooks like `useState`) or `@askpdf/kit`.
- Use `<WebLink href="https://example.com">label</WebLink>` for external references (opens safely in the host browser, not inside the sandbox).
- Every factual claim needs `<Cite id="src_…"/>` using ids from the Citation menu.
- Operations: `create` (title + source), `rewrite` (canvas_id + source), `str_replace` (exact-once edit), `view`.

Do not emit HTML canvases or JSON block layouts. Do not write `research_canvas(...)` in the user-visible answer text.