import assert from 'node:assert/strict';
import test from 'node:test';
import React, { act } from 'react';
import { createRoot } from 'react-dom/client';
import { JSDOM } from 'jsdom';
import fs from 'node:fs';
import path from 'node:path';

import {
  DEEP_RESEARCH_INVALID_LINK_MESSAGE,
  deepResearchBootstrapForSearch,
  resolveDeepResearchUrlRestorePhase,
} from '../src/lib/deep-research-url-restore.ts';
import { WORKSPACE_VIEW_DEEP_RESEARCH } from '../src/lib/workspace-deep-link.ts';
import ts from 'typescript';

const dataUrl = (source) => `data:text/javascript,${encodeURIComponent(source)}`;
const muiStub = dataUrl(`
export const Alert = ({ children }) => children ?? null;
export const Box = ({ children }) => children ?? null;
export const Button = ({ children, onClick }) => {
  const React = globalThis.React;
  return React.createElement("button", { type: "button", onClick }, children);
};
export const Paper = ({ children, ...props }) => {
  const React = globalThis.React;
  return React.createElement("div", props, children);
};
`);
const restoreStub = dataUrl(`
export const DEEP_RESEARCH_INVALID_LINK_MESSAGE = ${JSON.stringify(DEEP_RESEARCH_INVALID_LINK_MESSAGE)};
`);
const surfaceSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/DeepResearchInvalidLinkSurface.tsx'),
  'utf8',
);
const surfaceCompiled = ts.transpileModule(surfaceSource, {
  compilerOptions: {
    module: ts.ModuleKind.ESNext,
    target: ts.ScriptTarget.ES2022,
    jsx: ts.JsxEmit.ReactJSX,
  },
}).outputText
  .replace('from "react/jsx-runtime"', `from '${import.meta.resolve('react/jsx-runtime')}'`)
  .replace("from 'react'", `from '${import.meta.resolve('react')}'`)
  .replace("from '@mui/material'", `from '${muiStub}'`)
  .replace("from '../lib/deep-research-url-restore.ts'", `from '${restoreStub}'`);
const { default: DeepResearchInvalidLinkSurface } = await import(dataUrl(surfaceCompiled));

const taskPanelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/DeepResearchTaskPanel.tsx'),
  'utf8',
);
const secondaryPanelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/ThreadSecondaryPanel.tsx'),
  'utf8',
);

test('view=deep_research without thread fails closed at bootstrap', () => {
  const bootstrap = deepResearchBootstrapForSearch(`?view=${WORKSPACE_VIEW_DEEP_RESEARCH}`);
  assert.deepEqual(bootstrap, {
    slice: { open: true, taskId: null },
    restore: 'invalid',
  });
});

test('invalid deep research restore phase applies without an active thread', () => {
  const phase = resolveDeepResearchUrlRestorePhase('invalid', {
    applied: false,
    activeThreadId: null,
  });
  assert.equal(phase.kind, 'invalid');
  assert.equal(phase.message, DEEP_RESEARCH_INVALID_LINK_MESSAGE);
});

test('invalid deep research link surface renders fail-closed alert', () => {
  const dom = new JSDOM('<div id="root"></div>');
  globalThis.window = dom.window;
  globalThis.document = dom.window.document;
  globalThis.React = React;
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  let dismissed = false;
  const root = createRoot(document.getElementById('root'));
  act(() => {
    root.render(React.createElement(DeepResearchInvalidLinkSurface, {
      onDismiss: () => { dismissed = true; },
    }));
  });
  const alert = document.querySelector('[data-testid="deep-research-invalid-link-alert"]');
  assert.ok(alert);
  assert.match(alert.textContent, /invalid or the thread could not be loaded/);
  const button = alert.querySelector('button');
  assert.ok(button);
  act(() => button.click());
  assert.equal(dismissed, true);
});

test('ThreadSecondaryPanel shows invalid link surface when no thread is selected', () => {
  assert.match(secondaryPanelSource, /invalidDeepResearchLink && onDismissInvalidDeepResearchLink/);
  assert.match(secondaryPanelSource, /DeepResearchInvalidLinkSurface/);
});

test('plan review keeps a single cancel control on the lifecycle bar', () => {
  assert.doesNotMatch(taskPanelSource, /cancelTaskButton/);
  assert.match(taskPanelSource, /!reviewPanelOpen \? \(!task \?/);
  assert.match(taskPanelSource, /taskLifecycleBar/);
  assert.match(taskPanelSource, /action === 'cancel'/);
});