import test from 'node:test';
import assert from 'node:assert/strict';
import { JSDOM } from 'jsdom';
import React, { useCallback, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  workspaceUrlSelectionFromAppState,
  writeWorkspaceUrlSelection,
} from '../src/lib/workspace-url-sync.ts';
import { RESEARCH_CANVAS_TAB_ID } from '../src/lib/canvas-spec.ts';

function SliceReporter({ appState, onSlice }) {
  const [slice, setSlice] = useState({ open: false, taskId: null });
  const notify = useCallback((next) => {
    onSlice(next);
  }, [onSlice]);

  useEffect(() => {
    notify(slice);
    writeWorkspaceUrlSelection(workspaceUrlSelectionFromAppState({
      ...appState,
      deepResearchOpen: slice.open,
      deepResearchTaskId: slice.taskId,
    }));
  }, [appState, notify, slice]);

  return React.createElement('button', {
    type: 'button',
    'data-testid': 'toggle',
    onClick: () => setSlice((current) => ({
      open: !current.open,
      taskId: current.open ? null : 'task-1',
    })),
  }, 'toggle');
}

test('workspace URL slice sync does not exceed React update depth', async () => {
  const dom = new JSDOM('<div id="root"></div>', { url: 'http://localhost:3000/' });
  globalThis.window = dom.window;
  globalThis.document = dom.window.document;
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;

  let replaceCount = 0;
  const original = dom.window.history.replaceState.bind(dom.window.history);
  dom.window.history.replaceState = (...args) => {
    replaceCount += 1;
    return original(...args);
  };

  const appState = {
    activeProjectId: null,
    activeThreadId: 'thread-1',
    threadProjectId: null,
    activeTabId: RESEARCH_CANVAS_TAB_ID,
    activeCanvasId: 'canvas-1',
    deepResearchOpen: false,
    deepResearchTaskId: null,
  };

  function Host() {
    const [slice, setSlice] = useState({ open: false, taskId: null });
    const handleSlice = useCallback((next) => {
      setSlice((current) => (
        current.open === next.open && current.taskId === next.taskId ? current : next
      ));
    }, []);

    return React.createElement(SliceReporter, { appState, onSlice: handleSlice });
  }

  const root = createRoot(document.getElementById('root'));
  await React.act(async () => {
    root.render(React.createElement(Host));
    await Promise.resolve();
  });
  assert.ok(replaceCount <= 2);

  const toggle = document.querySelector('[data-testid="toggle"]');
  assert.ok(toggle);
  const clicks = replaceCount;
  await React.act(async () => {
    toggle.dispatchEvent(new dom.window.MouseEvent('click', { bubbles: true }));
    await Promise.resolve();
  });
  assert.ok(replaceCount <= clicks + 2);
});