import test from 'node:test';
import assert from 'node:assert/strict';
import { renderMermaidSvg } from '../mermaid-render.mjs';
import {
  mermaidSvgHasDrawableContent,
  sanitizeMermaidSvgMarkup,
} from '../mermaid-svg-sanitize.mjs';
import { Window } from 'happy-dom';

test('renderMermaidSvg includes labels, edges, and a non-degenerate viewBox', async () => {
  const chart = `flowchart TD
    A[Compute grows fast] --> C[Data-constrained pretraining]
    C --> H["Idea: think before predicting — unroll hard predictions into easier steps"]`;
  const out = await renderMermaidSvg(chart);
  assert.equal(out.ok, true, out.error || 'expected ok render');
  assert.match(out.svg, /<tspan[^>]*>Compute grows fast<\/tspan>/);
  assert.match(out.svg, /class="[^"]*flowchart-link[^"]*"/);
  const viewBox = /viewBox="([^"]+)"/i.exec(out.svg)?.[1]?.split(/\s+/).map(Number) ?? [];
  assert.ok(viewBox[2] > 32 && viewBox[3] > 32, `viewBox too small: ${viewBox.join(' ')}`);
  assert.equal(mermaidSvgHasDrawableContent(out.svg), true);
});

test('renderMermaidSvg rejects stripped SVG shells', async () => {
  const shell = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="-8 -8 16 16" width="100%"></svg>';
  assert.equal(mermaidSvgHasDrawableContent(shell), false);
  const w = new Window();
  const sanitizedShell = sanitizeMermaidSvgMarkup(shell, { window: w });
  assert.equal(mermaidSvgHasDrawableContent(sanitizedShell), false);
});

test('renderMermaidSvg fails closed when final SVG has no drawable content', async () => {
  const bad = await renderMermaidSvg('flowchart TD\n  %% empty');
  if (bad.ok) {
    assert.equal(mermaidSvgHasDrawableContent(bad.svg), true);
  } else {
    assert.ok(bad.error);
  }
});