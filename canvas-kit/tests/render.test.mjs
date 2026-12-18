import test from 'node:test';
import assert from 'node:assert/strict';
import { renderCanvasMarkup } from '../render.mjs';
import { validateCanvasSource } from '../validators.mjs';

const ALLOWED = ['src_doc_a'];

const LONG = ' '.repeat(12);

const MDX_SAMPLE = `# Findings

The evidence supports the conclusion across multiple benchmark slices. ${LONG}
<Cite id="src_doc_a" />
`;

const TSX_SAMPLE = `import React from 'react';
import { Cite } from '@askpdf/kit';

export default function Canvas() {
  return (
    <article>
      <h1>Findings</h1>
      <p>Evidence summary with enough characters for validation. ${LONG}</p>
      <Cite id="src_doc_a" />
    </article>
  );
}
`;

test('validate and render MDX with inline Cite', async () => {
  const v = await validateCanvasSource('mdx', MDX_SAMPLE, ALLOWED);
  assert.equal(v.ok, true, v.errors.join('; '));
  const html = await renderCanvasMarkup('mdx', MDX_SAMPLE);
  assert.match(html, /askpdf-cite/);
  assert.match(html, /data-cite-id="src_doc_a"/);
  assert.doesNotMatch(html, /<footer/);
});

test('validate and render TSX with inline Cite', async () => {
  const v = await validateCanvasSource('tsx', TSX_SAMPLE, ALLOWED);
  assert.equal(v.ok, true, v.errors.join('; '));
  const html = await renderCanvasMarkup('tsx', TSX_SAMPLE);
  assert.match(html, /askpdf-cite/);
  assert.match(html, /data-cite-id="src_doc_a"/);
});

test('validator surfaces compile errors for broken TSX', async () => {
  const broken = `export default function X() { return <unclosed`; 
  const v = await validateCanvasSource('tsx', broken + 'x'.repeat(80), ALLOWED);
  assert.equal(v.ok, false);
  assert.ok(v.errors.some((e) => e.includes('parse') || e.includes('compile')));
});