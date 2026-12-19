import assert from 'node:assert/strict';
import test from 'node:test';

import {
  buildCanvasMarkdownExport,
  sanitizeCanvasExportFilename,
} from '../src/lib/canvas-export.ts';

test('sanitizeCanvasExportFilename strips unsafe characters', () => {
  assert.equal(sanitizeCanvasExportFilename('Findings / Q4', '.md'), 'Findings Q4.md');
});

test('buildCanvasMarkdownExport prefixes title when source has no heading', () => {
  const md = buildCanvasMarkdownExport({
    schema_version: 2,
    format: 'mdx',
    title: 'Quarterly review',
    source: 'Body text here.',
    compiled_script: '',
  });
  assert.match(md, /^# Quarterly review/);
  assert.match(md, /Body text here/);
});