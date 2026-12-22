import assert from 'node:assert/strict';
import test from 'node:test';

import {
  dispatchCanvasComposerSeed,
  formatCanvasSectionFollowUpPrompt,
  CANVAS_COMPOSER_SEED_EVENT,
} from '../src/lib/canvas-composer-bridge.ts';

test('formatCanvasSectionFollowUpPrompt references canvas id, section, and excerpt', () => {
  const text = formatCanvasSectionFollowUpPrompt('canvas-42', 'Methods', 'We sampled ten reports.');
  assert.match(text, /canvas-42/);
  assert.match(text, /Methods/);
  assert.match(text, /ten reports/);
  assert.doesNotMatch(text, /^\s*$/);
});

test('dispatchCanvasComposerSeed publishes structured detail', () => {
  const details = [];
  const previousWindow = globalThis.window;
  globalThis.window = {
    dispatchEvent(event) {
      if (event?.type === CANVAS_COMPOSER_SEED_EVENT) details.push(event.detail);
      return true;
    },
  };
  try {
    dispatchCanvasComposerSeed({
      text: 'prompt',
      canvasId: 'c1',
      sectionTitle: 'Intro',
      excerpt: 'Note',
    });
    assert.equal(details.length, 1);
    assert.deepEqual(details[0], {
      text: 'prompt',
      canvasId: 'c1',
      sectionTitle: 'Intro',
      excerpt: 'Note',
    });
  } finally {
    globalThis.window = previousWindow;
  }
});