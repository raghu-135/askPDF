import assert from 'node:assert/strict';
import test from 'node:test';

import { formatCanvasSectionFollowUpPrompt } from '../src/lib/canvas-composer-bridge.ts';

test('formatCanvasSectionFollowUpPrompt references the section and excerpt', () => {
  const text = formatCanvasSectionFollowUpPrompt('Methods', 'We sampled ten reports.');
  assert.match(text, /Methods/);
  assert.match(text, /ten reports/);
  assert.doesNotMatch(text, /^\s*$/);
});