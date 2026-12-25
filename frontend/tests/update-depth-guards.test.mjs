import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

const threadSidebarSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/ThreadSidebar.tsx'),
  'utf8',
);
const chatInterfaceSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/ChatInterface.tsx'),
  'utf8',
);
const workbenchShellSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/workbench/WorkbenchShell.tsx'),
  'utf8',
);
const chromeSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/workbench/CollapsibleWorkspaceChrome.tsx'),
  'utf8',
);
const rootPanelHeightSource = fs.readFileSync(
  path.join(process.cwd(), 'src/hooks/useRootPanelHeight.ts'),
  'utf8',
);

test('ThreadSidebar virtual rows use the stable virtualizer measureElement ref', () => {
  assert.match(threadSidebarSource, /ref=\{threadVirtualizer\.measureElement\}/);
  assert.doesNotMatch(
    threadSidebarSource,
    /ref=\{\(node: HTMLDivElement \| null\) => threadVirtualizer\.measureElement\(node\)\}/,
  );
});

test('ChatInterface message rows use the stable virtualizer measureElement ref', () => {
  assert.match(chatInterfaceSource, /ref=\{messageVirtualizer\.measureElement\}/);
  assert.doesNotMatch(
    chatInterfaceSource,
    /messageVirtualizer\.measureElement\(node\)/,
  );
});

test('Workbench ResizeObserver guards container size updates', () => {
  assert.match(workbenchShellSource, /applyResizeDimensionsIfChanged/);
  assert.match(workbenchShellSource, /setContainerSize\(\(current\) =>/);
});

test('Workspace chrome overflow observer avoids redundant state writes', () => {
  assert.match(chromeSource, /setCollapsedOverflows\(\(current\) =>/);
});

test('Root panel height observer avoids redundant state writes', () => {
  assert.match(rootPanelHeightSource, /setRootHeight\(\(current\) =>/);
});