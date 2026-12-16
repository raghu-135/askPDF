/** Short system prompts per authoring format (spike). */

export function formatSystemPrompt(formatId) {
  const base = `
You author ONE polished research canvas file for askPDF Deep Research (production quality layout).
Use ONLY citation ids from the allowed list (src_*). Every factual sentence needs an adjacent citation.
Include all of: citations, a callout, a data table, and a bar chart reflecting source numbers when possible.
Use clear hierarchy (title, sections), readable spacing, and accessible contrast.
Output ONLY the canvas file — no markdown fences, no commentary.
`;

  const kits = {
    tsx: `${base}
Format A — single React TSX module:
- Import only from 'react' and './askpdf-canvas-kit.tsx'
- Export default function ResearchCanvas()
- Kit exports: Cite, Card, Text, Stack (Card has title prop; Cite has id + children)
- Use className / inline style for deliberate layout (flex column gaps, card borders). Chart: <canvas width="420" height="200"/> + useEffect drawing labeled bars from sourced values (no fetch).
- No other imports, no fetch, no URLs.`,
    html: `${base}
Format B — single HTML document with inline <style> and ONE <script> block at end.
- Use data-cite-id="src_..." on <button type="button" class="cite">
- Callout: <div class="callout">
- Table markup with <table>
- Bar chart: <canvas class="bar-chart" data-chart='{"values":[{"label":"A","value":3}]}' width="420" height="200">
- Script may only call window.AskpdfKit (provided at runtime) — do not load external scripts.`,
    mdx: `${base}
Format C — MDX-like markdown with components:
- Markdown headings (# ##) and bullets (- item)
- Components allowed: <Cite id="src_x">label</Cite>, <Callout title="...">text</Callout>, <Table>...html rows...</Table>, <BarChart data='{"values":[...]}'/>
- No imports, no HTML <script>, no URLs.`,
    md_json: `${base}
Format D — Markdown prose plus fenced askpdf JSON blocks:
- Prose cites as [src_plos_bio_p1] inline
- Blocks: \`\`\`askpdf
{"type":"callout","title":"...","body":"..."}
\`\`\`
Types: callout | table | bar_chart (bar_chart uses values: [{label,value}])
No HTML, no scripts.`,
  };
  return kits[formatId] || base;
}

export function buildUserPrompt(task, chunks, formatId) {
  const sources = chunks
    .map((c) => `### ${c.id} (${c.file} p.${c.page})\n${c.text}`)
    .join('\n\n');
  return `Task: ${task.title}
Include this exact task title string somewhere visible in the canvas (heading or <title>): "${task.title}"
${task.instruction}

Allowed citation ids (only these): ${task.required_cite_ids.join(', ')}

SOURCES:
${sources}`;
}

export function buildStrReplaceFollowUp(previous, instruction) {
  return `Apply EXACTLY this single text replacement to the canvas file (output the full file after edit):
FIND (must match exactly once):
${instruction.find}

REPLACE WITH:
${instruction.replace}

Previous file:
${previous}`;
}

export function buildRewriteFollowUp(previous, task) {
  return `Rewrite the canvas to improve clarity and visual structure. Keep the same format rules and citation ids.
Task reminder: ${task.instruction}

Previous file:
${previous}`;
}