import assert from 'node:assert/strict';
import test from 'node:test';

import {
  applyResizeDimensionsIfChanged,
  resizeDimensionsChanged,
} from '../src/lib/resize-observer-guards.ts';

test('resizeDimensionsChanged ignores sub-pixel noise', () => {
  assert.equal(resizeDimensionsChanged({ width: 100, height: 50 }, { width: 100.2, height: 50.2 }), false);
  assert.equal(resizeDimensionsChanged({ width: 100, height: 50 }, { width: 101, height: 50 }), true);
});

test('applyResizeDimensionsIfChanged preserves previous size when unchanged', () => {
  const previous = { width: 320, height: 480 };
  assert.deepEqual(applyResizeDimensionsIfChanged(previous, { width: 320.3, height: 480.1 }), previous);
});