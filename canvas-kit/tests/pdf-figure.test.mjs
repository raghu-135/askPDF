import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { validateCanvasSource } from '../validators.mjs';
import { findSecurityViolation } from '../security-patterns.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const shellPath = path.resolve(__dirname, '../../frontend/public/canvas-sandbox/shell.html');

const ALLOWED = ['src_doc_a'];
const LONG = ' '.repeat(12);

test('shell CSP allows data images only', () => {
  const shell = fs.readFileSync(shellPath, 'utf8');
  assert.match(shell, /img-src data:/);
  assert.doesNotMatch(shell, /connect-src[^;]*http/);
});

test('PdfFigure source tracks resolved page from figure response', async () => {
  const kitSource = fs.readFileSync(path.resolve(__dirname, '../kit.jsx'), 'utf8');
  assert.match(kitSource, /setResolvedPage\(Number\(data\.page\)\)/);
  assert.match(kitSource, /View in PDF \(p\. \$\{resolvedPage\}\)/);
});

test('rejects PdfFigure without assetId or page', async () => {
  const source = `# Figures

<PdfFigure documentId="file-hash-1" caption="Missing target" />

<Cite id="src_doc_a" />
${LONG}`;
  const result = await validateCanvasSource('mdx', source, ALLOWED);
  assert.equal(result.ok, false);
  assert.match(result.errors.join('; '), /assetId or page/);
});

test('blocks raw data img in authored source but allows PdfFigure', async () => {
  assert.ok(findSecurityViolation('<img src="data:image/png;base64,abc" />'));
  const source = `# Figures

<PdfFigure documentId="file-hash-1" assetId="element-1" page={2} caption="Revenue chart" />

<Cite id="src_doc_a" />
${LONG}`;
  const result = await validateCanvasSource('mdx', source, ALLOWED);
  assert.equal(result.ok, true, result.errors.join('; '));
});