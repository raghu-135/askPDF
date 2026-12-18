import test from 'node:test';
import assert from 'node:assert/strict';
import { validateCanvasSource } from '../validators.mjs';
import { renderCanvasMarkup } from '../render.mjs';
import { compileCanvasIframeBootScript, assertBootScriptCspSafe } from '../compile.mjs';
import { findSecurityViolation } from '../security-patterns.mjs';

const ALLOWED = ['src_doc_a'];
const LONG = ' '.repeat(12);

test('allows https URLs in prose but blocks fetch and remote img', () => {
  assert.equal(findSecurityViolation('See https://example.com for details'), null);
  assert.ok(findSecurityViolation("fetch('http://evil')"));
  assert.ok(findSecurityViolation('<img src="https://cdn.example/x.png" />'));
});

test('TSX named react imports compile', async () => {
  const source = `import { useState, useMemo } from 'react';
import { Cite, Badge } from '@askpdf/kit';

export default function Canvas() {
  const [n] = useState(0);
  const label = useMemo(() => 'v' + n, [n]);
  return (
    <article>
      <p>Named import canvas with enough length for validation gate. ${LONG}</p>
      <Badge tone="success">{label}</Badge>
      <Cite id="src_doc_a" />
    </article>
  );
}`;
  const v = await validateCanvasSource('tsx', source, ALLOWED);
  assert.equal(v.ok, true, v.errors.join('; '));
  const boot = await compileCanvasIframeBootScript('tsx', source);
  assertBootScriptCspSafe(boot);
});

test('MDX GFM table, math, and mermaid render', async () => {
  const source = `# Analysis

| Metric | Value |
| --- | --- |
| Score | 42 |

Inline math $x^2$ and display:

$$
\\alpha + \\beta
$$

\`\`\`mermaid
graph TD
  A[Start] --> B[End]
\`\`\`

<Cite id="src_doc_a" />
${LONG}`;
  const v = await validateCanvasSource('mdx', source, ALLOWED);
  assert.equal(v.ok, true, v.errors.join('; '));
  const html = await renderCanvasMarkup('mdx', source);
  assert.match(html, /<table>/);
  assert.match(html, /askpdf-math|mathml/i);
  assert.match(html, /<svg/i);
});

test('invalid mermaid produces contained error figure', async () => {
  const source = `# Bad diagram

Broken syntax below should not fail the whole canvas compile path for authors.

\`\`\`mermaid
not valid syntax [[[
\`\`\`

<Cite id="src_doc_a" />
${LONG}${LONG}`;
  const v = await validateCanvasSource('mdx', source, ALLOWED);
  assert.equal(v.ok, true, v.errors.join('; '));
  const html = await renderCanvasMarkup('mdx', source);
  assert.match(html, /askpdf-mermaid-error/);
});

test('interactive kit components render expected structure', async () => {
  const source = `# UI kit

<Tabs>
  <Tab label="One">First tab body with enough text for humans.</Tab>
  <Tab label="Two">Second tab body with enough text for humans.</Tab>
</Tabs>

<Table columns={['A', 'B']} rows={[['1', '2'], ['3', '4']]} sortable />

<BarChart data={[{ x: 'Q1', y: 3 }, { x: 'Q2', y: 5 }]} xKey="x" yKey="y" title="Trend" />

<LineChart data={[{ x: 'Q1', a: 1 }, { x: 'Q2', a: 4 }]} xKey="x" yKeys={['a']} />

<MetricGrid>
  <MetricCard label="Users" value="120" delta="+4%" />
</MetricGrid>

<Cite id="src_doc_a" />
${LONG}`;
  const html = await renderCanvasMarkup('mdx', source);
  assert.match(html, /role="tablist"/);
  assert.match(html, /askpdf-chart-svg/);
  assert.match(html, /askpdf-metric-card/);
});

test('WebLink in TSX validates and compiles', async () => {
  const source = `import { WebLink, Cite } from '@askpdf/kit';

export default function Canvas() {
  return (
    <article>
      <p>Reference https://example.com/doc in prose and a safe link below. ${LONG}</p>
      <WebLink href="https://example.com">Example</WebLink>
      <Cite id="src_doc_a" />
    </article>
  );
}`;
  const v = await validateCanvasSource('tsx', source, ALLOWED);
  assert.equal(v.ok, true, v.errors.join('; '));
});