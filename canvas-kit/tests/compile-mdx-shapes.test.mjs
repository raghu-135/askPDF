import test from 'node:test';
import assert from 'node:assert/strict';
import { compileMdxComponentBody } from '../compile-core.mjs';

const LONG = ' '.repeat(14);

function compileOrFail(source) {
  const body = compileMdxComponentBody(source);
  assert.doesNotMatch(body, /\bconst\s*\{[^}]*jsx[^}]*\}\s*=\s*arguments\[0\]/);
  assert.doesNotMatch(body, /\b(let|var)\s*\{[^}]*\}\s*=\s*arguments\[0\]/);
  assert.match(body, /function MDXContent/);
  assert.match(body, /return MDXContent;/);
  return body;
}

test('compiles lone PdfFigure MDX without jsx redeclare', () => {
  const docId = 'a'.repeat(32);
  compileOrFail(`# Figure\n\n<PdfFigure documentId="${docId}" assetId="pic-1" />\n\n${LONG}`);
});

test('compiles table-only MDX', () => {
  compileOrFail(`# Table\n\n| A | B |\n| - | - |\n| 1 | 2 |\n\n${LONG}`);
});

test('compiles list-only MDX', () => {
  compileOrFail(`# List\n\n- first item with enough padding ${LONG}\n- second\n`);
});

test('compiles single-heading MDX', () => {
  compileOrFail(`# Only heading with trailing padding ${LONG}`);
});

test('compiles MDX with export const alongside MDXContent', () => {
  const body = compileOrFail(`export const meta = { title: 'x' };\n\n# Body ${LONG}`);
  assert.match(body, /const meta\s*=/);
  assert.doesNotMatch(body, /return\s*\{[^}]*default:\s*MDXContent/);
});