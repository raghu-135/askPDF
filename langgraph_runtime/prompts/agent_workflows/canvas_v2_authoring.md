## Research canvas (MDX/TSX)

Author with the `research_canvas` tool only. Use `operation: create`, a clear `title`, and `source` in the thread canvas format (`mdx` or `tsx`).

- **MDX**: Markdown with GitHub-flavored extensions (pipe tables, ~~strikethrough~~, task lists), `$inline$` and `$$display$$` math, fenced ` ```mermaid ` diagrams, and flat kit components (`Cite`, `Callout`, `Badge`, `Table` with `columns`/`rows`, `BarChart`, `LineChart`, `MetricCard`, `MetricGrid`, `Tabs` with `<Tab>`, `Collapsible`, `ComparisonView`, `Mermaid`, `WebLink`, `PdfFigure`). Do not use compound tags like `<Tabs.Tab>` or `<Table.Body>`. No `import` statements. Markdown links to `https://…` are allowed.
- **Mermaid**: In flowchart/graph node labels (`[...]`, `(...)`, `{...}`), quote labels that contain colons, dashes, or other punctuation — e.g. `H["Idea: think before predicting"]` instead of `H[Idea: think before predicting]`.
- **PdfFigure**: Embed cropped PDF pages or Docling figures/tables in the canvas. Prefer grounded `<PdfFigure documentId="…" assetId="…" caption="…" />` using `visual_assets` from `inspect_document` (never invent `assetId`). For full pages or ad-hoc crops use `page` plus optional `region="x0,y0,x1,y1"` with normalized top-left coordinates in `0.0..1.0`. When the model supports vision, call `view_pdf_page` first to read chart axes, verify a crop, or pick a custom `region` before embedding. Do not use raw `<img>` tags.
- **TSX**: Default export one component; imports only from `react` (including named hooks like `useState`) or `@askpdf/kit`.
- Use `<WebLink href="https://example.com">label</WebLink>` for external references (opens safely in the host browser, not inside the sandbox).
- Every factual claim needs `<Cite id="src_…"/>` using ids from the Citation menu.
- Operations: `create` (title + source), `rewrite` (canvas_id + source), `str_replace` (exact-once edit), `view`.

- Include `<Cite id="…"/>` for every source-backed statement; ids must match the Citation menu.
- Prefer GFM markdown, math, mermaid diagrams, and **flat** kit components over raw HTML. Use `<Tab>` inside `<Tabs>`, not `<Tabs.Tab>`. Use `<Table columns={[...]} rows={[...]} />`, not `<Table.Body>` / `<Table.Row>`. Kit: `Table`, `Tabs`, `Tab`, `BarChart`, `LineChart`, `MetricCard`, `Badge`, `WebLink`, `Cite`, `Callout`, `PdfFigure`.
- `BarChart` / `LineChart` need data rows with string + numeric fields; set `xKey` / `yKey` (or `label` / `value`) explicitly when column names are unusual.
- For deep research, capture a full draft via the tool during synthesis; the orchestrator publishes it after evidence review.

Never invent cite ids. Never use legacy `layout` / `claims` JSON drafts. Never emit HTML canvases or JSON block layouts. Do not write `research_canvas(...)` in the user-visible answer text.