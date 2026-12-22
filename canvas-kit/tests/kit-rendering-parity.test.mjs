import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { renderCanvasMarkup } from '../render.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const LONG = ' '.repeat(12);

test('inline MathBlock renders span and stays inline in prose', async () => {
  const source = `# Math

Training set $D_{train}$ continues in the same sentence after math.

<Cite id="src_doc_a" />
${LONG}`;
  const html = await renderCanvasMarkup('mdx', source);
  assert.match(html, /<span class="askpdf-math askpdf-math-inline"/);
  assert.doesNotMatch(html, /<div class="askpdf-math askpdf-math-inline"/);
  assert.match(html, /Training set[\s\S]*askpdf-math-inline[\s\S]*continues in the same sentence/);
});

test('display MathBlock renders div.askpdf-math-display', async () => {
  const source = `# Math

$$
\\alpha + \\beta
$$

<Cite id="src_doc_a" />
${LONG}`;
  const html = await renderCanvasMarkup('mdx', source);
  assert.match(html, /<div class="askpdf-math askpdf-math-display"/);
});

test('Callout honors type alias and title', async () => {
  const source = `# Callout

<Callout type="note" title="Provenance note">
Body text for the callout block.
</Callout>

<Cite id="src_doc_a" />
${LONG}`;
  const html = await renderCanvasMarkup('mdx', source);
  assert.match(html, /askpdf-callout-note/);
  assert.match(html, /askpdf-callout-title[^>]*>Provenance note/);
  assert.match(html, /askpdf-callout-body/);
});

test('frame-styles includes GFM table rules shared with askpdf-table', () => {
  const css = readFileSync(path.join(__dirname, '../frame-styles.css'), 'utf8');
  assert.match(css, /\.askpdf-table,\s*\n?table \{/);
  assert.match(css, /table th,\s*\n?table td/);
  assert.match(css, /\.askpdf-math-inline/);
});