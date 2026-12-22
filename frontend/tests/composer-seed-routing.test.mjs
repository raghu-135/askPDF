import assert from 'node:assert/strict';
import test from 'node:test';

import {
  deepResearchComposerSurface,
  deepResearchReadOnlySeedHelperText,
  deepResearchStateAfterThreadChange,
  routeCanvasComposerSeed,
  shouldSeedChatComposer,
} from '../src/lib/composer-seed-routing.ts';

test('routeCanvasComposerSeed sends seeds to the visible composer owner', () => {
  assert.equal(routeCanvasComposerSeed(false), 'chat');
  assert.equal(routeCanvasComposerSeed(true), 'deep_research');
  assert.equal(shouldSeedChatComposer(false), true);
  assert.equal(shouldSeedChatComposer(true), false);
});

test('deepResearchComposerSurface prefers steer while a task is running', () => {
  assert.equal(deepResearchComposerSurface({
    hasTask: true,
    taskStatus: 'running',
    contractInvalid: false,
    reviewPanelOpen: false,
    steerVisible: true,
  }), 'steer');
  assert.equal(deepResearchComposerSurface({
    hasTask: true,
    taskStatus: 'completed',
    contractInvalid: false,
    reviewPanelOpen: false,
    steerVisible: false,
  }), 'read_only_seed');
  assert.equal(deepResearchComposerSurface({
    hasTask: false,
    contractInvalid: false,
    reviewPanelOpen: false,
    steerVisible: false,
  }), 'objective');
});

test('deepResearchReadOnlySeedHelperText guides post-accept follow-up', () => {
  assert.match(deepResearchReadOnlySeedHelperText('completed'), /new Deep Research task/);
});

test('deepResearchStateAfterThreadChange closes deep research on thread switch', () => {
  assert.equal(deepResearchStateAfterThreadChange('a', 'a'), null);
  assert.deepEqual(deepResearchStateAfterThreadChange('a', 'b'), {
    deepResearchOpen: false,
    deepResearchTaskId: null,
  });
});