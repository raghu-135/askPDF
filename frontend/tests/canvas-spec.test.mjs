import assert from 'node:assert/strict';
import test from 'node:test';

import { documentCitationTarget, isCanvasSpecV2 } from '../src/lib/canvas-spec.ts';

test('chunk citations can highlight every sentence id', () => {
  assert.deepEqual(
    documentCitationTarget({
      kind: 'document',
      label: 'Chunk',
      file_hash: 'abc',
      sentence_id: 7,
      sentence_ids: [7, 8, 9],
    }),
    { fileHash: 'abc', sentenceId: 7, sentenceIds: [7, 8, 9], play: false },
  );
});

test('document citations expose file hash and sentence id', () => {
  assert.deepEqual(
    documentCitationTarget({ kind: 'document', label: 'Paper', file_hash: 'abc', sentence_id: 4 }),
    { fileHash: 'abc', sentenceId: 4, sentenceIds: [4], play: false },
  );
  assert.equal(documentCitationTarget({ kind: 'web', label: 'Note', url: 'https://example.com' }), null);
});

test('isCanvasSpecV2 accepts schema_version 2 only', () => {
  assert.equal(isCanvasSpecV2({
    schema_version: 2,
    format: 'mdx',
    title: 'T',
    source: 'x',
    compiled_script: 'y',
  }), true);
  assert.equal(isCanvasSpecV2(null), false);
  assert.equal(isCanvasSpecV2({ schema_version: 1, title: 'Legacy', sections: [] }), false);
});