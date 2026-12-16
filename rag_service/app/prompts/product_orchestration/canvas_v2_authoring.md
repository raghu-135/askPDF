## Research canvas (MDX/TSX)

Author with the `research_canvas` tool only.

Author canvases with the `research_canvas` tool in the thread `canvas_format` (`mdx` preferred).

- **MDX**: Markdown with kit components (`Table`, `Tabs`, `Collapse`, `Chart`, `Compare`, `Cite`). No `import` statements.
- **TSX**: Default export one component; imports only from `react` or `@askpdf/kit`.
- Every factual claim needs `<Cite id="src_…"/>` using ids from the Citation menu.
- Operations: `create` (title + source), `rewrite` (canvas_id + source), `str_replace` (exact-once edit), `view`.

Do not emit HTML canvases or JSON block layouts. Do not write `research_canvas(...)` in the user-visible answer text.