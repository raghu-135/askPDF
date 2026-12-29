import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const sidebarSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/ThreadSidebar.tsx'),
  'utf8',
);
const panelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/ThreadSecondaryPanel.tsx'),
  'utf8',
);

test('ThreadSidebar header state sync uses a stable callback ref', () => {
  assert.match(sidebarSource, /onHeaderStateChangeRef/);
  assert.match(sidebarSource, /onHeaderStateChangeRef\.current\?\.\(headerStateRef\.current\)/);
  assert.match(sidebarSource, /headerStateSignature/);
  assert.doesNotMatch(sidebarSource, /\[headerState, onHeaderStateChange\]/);
});

test('ThreadSecondaryPanel memoizes header state bridge', () => {
  assert.match(panelSource, /useCallback\(\(state: ThreadSidebarHeaderState \| null\)/);
  assert.match(panelSource, /threadSidebarHeaderStateSignature/);
});

test('ThreadSidebar publishes header state by signature, not object identity', () => {
  assert.match(sidebarSource, /headerStateSignature/);
  assert.match(sidebarSource, /threadSidebarHeaderStateSignature\(headerState\)/);
});