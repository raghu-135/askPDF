import assert from 'node:assert/strict';
import test from 'node:test';

import { shouldAcceptCanvasComposerSeed } from '../src/lib/canvas-composer-seed-guard.ts';

test('shouldAcceptCanvasComposerSeed ignores empty canvas ids', () => {
  assert.equal(shouldAcceptCanvasComposerSeed({ text: 'seed', canvasId: '', sectionTitle: '', excerpt: '' }), false);
  assert.equal(shouldAcceptCanvasComposerSeed({ text: 'seed', canvasId: '  ', sectionTitle: '', excerpt: '' }), false);
  assert.equal(shouldAcceptCanvasComposerSeed({ text: 'seed', canvasId: 'canvas-1', sectionTitle: '', excerpt: '' }), true);
});