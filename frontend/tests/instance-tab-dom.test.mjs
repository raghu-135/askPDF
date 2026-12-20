import assert from 'node:assert/strict';
import test from 'node:test';

import { closeInstanceTab } from '../src/lib/instance-tabs.ts';

test('closeInstanceTab returns tabs and next active id as one snapshot', () => {
  const tabs = [{ id: 'a' }, { id: 'b' }, { id: 'c' }];
  const result = closeInstanceTab(tabs, 'b', 'b');
  assert.deepEqual(result.tabs.map((tab) => tab.id), ['a', 'c']);
  assert.equal(result.activeId, 'a');
});