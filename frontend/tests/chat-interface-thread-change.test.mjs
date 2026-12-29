import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

import { deepResearchStateAfterThreadChange } from '../src/lib/composer-seed-routing.ts';

const chatInterfaceSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/ChatInterface.tsx'),
  'utf8',
);

test('ChatInterface resets deep research when the active thread changes', () => {
  assert.match(chatInterfaceSource, /deepResearchStateAfterThreadChange/);
  assert.match(chatInterfaceSource, /setDeepResearchOpen\(reset\.deepResearchOpen\)/);
  assert.match(chatInterfaceSource, /setDeepResearchTaskId\(reset\.deepResearchTaskId\)/);
  assert.match(chatInterfaceSource, /onDeepResearchUrlSliceChange\?\./);
  assert.match(chatInterfaceSource, /deepResearchUrlRestore == null/);
  assert.match(chatInterfaceSource, /resolveDeepResearchUrlRestorePhase/);
  assert.match(chatInterfaceSource, /phase\.kind === 'invalid'/);
  assert.match(chatInterfaceSource, /deepResearchOpen && !isTestRuntime/);
  assert.match(chatInterfaceSource, /deepResearchUrlRestoreError/);
});

test('deepResearchStateAfterThreadChange is null for the same thread id', () => {
  assert.equal(deepResearchStateAfterThreadChange('thread-a', 'thread-a'), null);
});