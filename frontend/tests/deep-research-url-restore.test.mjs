import assert from 'node:assert/strict';
import test from 'node:test';

import {
  DEEP_RESEARCH_INVALID_LINK_MESSAGE,
  chatSurfaceWithoutActiveThread,
  deepResearchBootstrapForSearch,
  resolveDeepResearchUrlRestorePhase,
} from '../src/lib/deep-research-url-restore.ts';
import { bootstrapThreadWorkspaceUrl } from '../src/lib/workspace-url-thread-bootstrap.ts';
import {
  shouldRenderDeepResearchComposerInputs,
  shouldRenderDeepResearchLifecycleChrome,
} from '../src/lib/deep-research-task-chrome.ts';
import { WORKSPACE_VIEW_DEEP_RESEARCH } from '../src/lib/workspace-deep-link.ts';
import fs from 'node:fs';
import path from 'node:path';

const taskPanelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/DeepResearchTaskPanel.tsx'),
  'utf8',
);

test('view=deep_research without thread fails closed at bootstrap', () => {
  const bootstrap = deepResearchBootstrapForSearch(`?view=${WORKSPACE_VIEW_DEEP_RESEARCH}`);
  assert.deepEqual(bootstrap, {
    slice: { open: true, taskId: null },
    restore: 'invalid',
  });
});

test('invalid deep research restore opens fail-closed chat surface without a thread', () => {
  const phase = resolveDeepResearchUrlRestorePhase('invalid', {
    applied: false,
    activeThreadId: null,
  });
  assert.equal(phase.kind, 'invalid');
  assert.equal(phase.message, DEEP_RESEARCH_INVALID_LINK_MESSAGE);

  const surface = chatSurfaceWithoutActiveThread(true, DEEP_RESEARCH_INVALID_LINK_MESSAGE);
  assert.equal(surface.kind, 'deep_research_error');
  assert.match(surface.message, /invalid or the thread could not be loaded/);
});

test('missing thread deep link shows error surface instead of empty home', () => {
  const surface = chatSurfaceWithoutActiveThread(false, null);
  assert.equal(surface.kind, 'no_thread_selected');

  const afterRestore = chatSurfaceWithoutActiveThread(
    true,
    DEEP_RESEARCH_INVALID_LINK_MESSAGE,
  );
  assert.equal(afterRestore.kind, 'deep_research_error');
});

test('unknown thread on deep research link marks restore invalid instead of throwing', async () => {
  const outcome = await bootstrapThreadWorkspaceUrl({
    threadId: 'not-a-real-thread',
    deepResearchFromUrl: { open: true, taskId: null },
    getThread: async () => {
      throw new Error('{"detail":"Thread not found"}');
    },
    handleThreadSelect: async () => {},
  });
  assert.deepEqual(outcome, { status: 'failed', restore: 'invalid' });
});

test('lifecycle chrome stays visible while review panels hide composer inputs', () => {
  assert.equal(shouldRenderDeepResearchLifecycleChrome(false, true), true);
  assert.equal(shouldRenderDeepResearchLifecycleChrome(false, true) && shouldRenderDeepResearchComposerInputs(true), false);
  assert.equal(shouldRenderDeepResearchComposerInputs(false), true);
});