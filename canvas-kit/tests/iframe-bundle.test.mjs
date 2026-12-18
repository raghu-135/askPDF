import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { compileCanvasIframeBootScript } from '../compile.mjs';
import { renderBootScriptToStaticMarkup } from '../compile-boot-test-harness.mjs';
import { assertBootScriptCspSafe } from '../compile.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const runtimePath = path.resolve(__dirname, '../../frontend/public/canvas-sandbox/runtime.js');

const FORBIDDEN_RUNTIME = [
  /\beval\s*\(/,
  /\bnew\s+Function\b/,
  /@mdx-js\/mdx/,
  /\bsucrase\b/,
  /\bevaluateSync\b/,
  /compile-browser/,
];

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

test('built iframe runtime has no eval, Function ctor, or MDX/TSX compilers', () => {
  assert.ok(fs.existsSync(runtimePath), `missing ${runtimePath} — run scripts/build-canvas-kit.sh`);
  const runtime = fs.readFileSync(runtimePath, 'utf8');
  for (const re of FORBIDDEN_RUNTIME) {
    assert.doesNotMatch(runtime, re, `forbidden pattern in runtime.js: ${re}`);
  }
});

test('server-compiled MDX boot renders inline Cite via kit', async () => {
  const boot = await compileCanvasIframeBootScript('mdx', MDX_SAMPLE);
  assertBootScriptCspSafe(boot);
  const html = renderBootScriptToStaticMarkup(boot);
  assert.match(html, /askpdf-cite/);
  assert.match(html, /data-cite-id="src_doc_a"/);
});

test('server-compiled TSX boot renders inline Cite via kit', async () => {
  const boot = await compileCanvasIframeBootScript('tsx', TSX_SAMPLE);
  assertBootScriptCspSafe(boot);
  const html = renderBootScriptToStaticMarkup(boot);
  assert.match(html, /askpdf-cite/);
  assert.match(html, /data-cite-id="src_doc_a"/);
});