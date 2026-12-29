import test from 'node:test';
import assert from 'node:assert/strict';
import { JSDOM } from 'jsdom';
import {
  workspaceUrlBootstrapFromSearch,
  workspaceUrlSearchFromSelection,
  workspaceUrlSelectionFromAppState,
  workspaceUrlSelectionFromSearch,
  workspaceUrlSelectionsEqual,
  writeWorkspaceUrlSelection,
} from '../src/lib/workspace-url-sync.ts';
import { RESEARCH_CANVAS_TAB_ID } from '../src/lib/canvas-spec.ts';
import { WORKSPACE_VIEW_DEEP_RESEARCH } from '../src/lib/workspace-deep-link.ts';

test('workspaceUrlSearchFromSelection encodes thread, project, canvas, and deep research', () => {
  const search = workspaceUrlSearchFromSelection({
    scope: 'thread',
    threadId: 'thread-1',
    projectId: 'proj-1',
    canvasId: 'canvas-9',
    deepResearch: { open: true, taskId: 'task-7' },
  });
  assert.match(search, /\?thread=thread-1/);
  assert.match(search, /project=proj-1/);
  assert.match(search, /canvas=canvas-9/);
  assert.match(search, new RegExp(`view=${WORKSPACE_VIEW_DEEP_RESEARCH}`));
  assert.match(search, /task=task-7/);
});

test('workspaceUrlBootstrapFromSearch restores thread-only links', () => {
  const bootstrap = workspaceUrlBootstrapFromSearch('?thread=t-only');
  assert.deepEqual(bootstrap, {
    kind: 'thread',
    threadId: 't-only',
    projectId: null,
    canvasId: null,
    deepResearch: null,
  });
});

test('workspaceUrlSelectionFromAppState maps active canvas tab to canvas param', () => {
  const selection = workspaceUrlSelectionFromAppState({
    activeProjectId: null,
    activeThreadId: 't1',
    threadProjectId: 'p1',
    activeTabId: RESEARCH_CANVAS_TAB_ID,
    activeCanvasId: 'c1',
    deepResearchOpen: false,
    deepResearchTaskId: null,
  });
  assert.deepEqual(selection, {
    scope: 'thread',
    threadId: 't1',
    projectId: 'p1',
    canvasId: 'c1',
    deepResearch: null,
  });
});

test('writeWorkspaceUrlSelection skips redundant replaceState', () => {
  const dom = new JSDOM('http://localhost:3000/?thread=t1&canvas=c1', { url: 'http://localhost:3000/?thread=t1&canvas=c1' });
  globalThis.window = dom.window;
  globalThis.history = dom.window.history;

  let replaceCount = 0;
  const original = dom.window.history.replaceState.bind(dom.window.history);
  dom.window.history.replaceState = (...args) => {
    replaceCount += 1;
    return original(...args);
  };

  writeWorkspaceUrlSelection(workspaceUrlSelectionFromSearch('?thread=t1&canvas=c1'));
  assert.equal(replaceCount, 0);

  writeWorkspaceUrlSelection({
    scope: 'thread',
    threadId: 't1',
    projectId: null,
    canvasId: 'c2',
    deepResearch: null,
  });
  assert.equal(replaceCount, 1);
  assert.match(dom.window.location.search, /canvas=c2/);
});

test('workspaceUrlSelectionsEqual treats deep research task ids distinctly', () => {
  const base = {
    scope: 'thread',
    threadId: 't',
    projectId: null,
    canvasId: null,
    deepResearch: { open: true, taskId: 'a' },
  };
  assert.equal(
    workspaceUrlSelectionsEqual(base, { ...base, deepResearch: { open: true, taskId: 'b' } }),
    false,
  );
});