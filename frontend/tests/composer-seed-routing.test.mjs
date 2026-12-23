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
  }), 'follow_up');
  assert.equal(deepResearchComposerSurface({
    hasTask: false,
    contractInvalid: false,
    reviewPanelOpen: false,
    steerVisible: false,
  }), 'objective');
});

test('deepResearchComposerSurface hides follow-up when contract is invalid', () => {
  assert.equal(deepResearchComposerSurface({
    hasTask: true,
    taskStatus: 'completed',
    contractInvalid: true,
    reviewPanelOpen: false,
    steerVisible: false,
  }), 'none');
  assert.equal(deepResearchComposerSurface({
    hasTask: true,
    taskStatus: 'running',
    contractInvalid: true,
    reviewPanelOpen: false,
    steerVisible: true,
  }), 'none');
});

test('deepResearchReadOnlySeedHelperText guides terminal tasks', () => {
  assert.match(deepResearchReadOnlySeedHelperText('failed'), /new Deep Research task/);
});

test('deepResearchStateAfterThreadChange closes deep research on thread switch', () => {
  assert.equal(deepResearchStateAfterThreadChange('a', 'a'), null);
  assert.deepEqual(deepResearchStateAfterThreadChange('a', 'b'), {
    deepResearchOpen: false,
    deepResearchTaskId: null,
  });
});