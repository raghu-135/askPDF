import test from 'node:test';
import assert from 'node:assert/strict';
import { mermaidLabelNeedsQuoting, sanitizeMermaidChart } from '../mermaid-sanitize.mjs';
import { renderMermaidSvg } from '../mermaid-render.mjs';

test('mermaidLabelNeedsQuoting detects colon and em dash labels', () => {
  assert.equal(mermaidLabelNeedsQuoting('Compute grows fast'), false);
  assert.equal(mermaidLabelNeedsQuoting('Idea: think before predicting'), true);
  assert.equal(mermaidLabelNeedsQuoting('"already quoted"'), false);
});

test('sanitizeMermaidChart quotes TRIP flowchart node labels', () => {
  const chart = `flowchart TD
    A[Compute grows fast] --> C[Data-constrained pretraining]
    G --> H[Idea: think before predicting — unroll hard predictions into easier steps]`;
  const sanitized = sanitizeMermaidChart(chart);
  assert.match(sanitized, /H\["Idea: think before predicting — unroll hard predictions into easier steps"\]/);
  assert.match(sanitized, /A\[Compute grows fast\]/);
});

test('sanitizeMermaidChart leaves sequence diagrams untouched', () => {
  const seq = `sequenceDiagram
    Alice->>Bob: Hello: world`;
  assert.equal(sanitizeMermaidChart(seq), seq);
});

test('renderMermaidSvg renders TRIP diagram after sanitization', async () => {
  const chart = `flowchart TD
    A[Compute grows fast] --> C[Data-constrained pretraining]
    G --> H[Idea: think before predicting — unroll hard predictions into easier steps]`;
  const out = await renderMermaidSvg(chart);
  assert.equal(out.ok, true, out.error || 'expected svg');
  assert.match(out.svg, /<svg/i);
  assert.match(out.svg, /<tspan[^>]*>[\s\S]*Idea:/);
  const viewBox = /viewBox="([^"]+)"/i.exec(out.svg)?.[1]?.split(/\s+/).map(Number) ?? [];
  assert.ok(viewBox[2] > 32 && viewBox[3] > 32);
});