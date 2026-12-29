import { parseDeepResearchWorkspaceDeepLink } from './workspace-deep-link.ts';

export const DEEP_RESEARCH_INVALID_LINK_MESSAGE =
  'This Deep Research link is invalid or the thread could not be loaded.';

export const DEEP_RESEARCH_TASK_NOT_ON_THREAD_MESSAGE =
  'The requested Deep Research task is not on this thread.';

export const DEEP_RESEARCH_TASKS_LOAD_FAILED_MESSAGE =
  'Deep Research tasks could not be loaded for this link.';

export type DeepResearchUrlRestoreState =
  | { taskId: string | null }
  | 'invalid'
  | null;

export type DeepResearchUrlRestorePhase =
  | { kind: 'idle' }
  | { kind: 'invalid'; message: string }
  | { kind: 'open_thread'; taskId: string | null }
  | { kind: 'wait_for_thread' };

export const resolveDeepResearchUrlRestorePhase = (
  restore: DeepResearchUrlRestoreState,
  options: { applied: boolean; activeThreadId: string | null },
): DeepResearchUrlRestorePhase => {
  if (options.applied) return { kind: 'idle' };
  if (restore === 'invalid') {
    return { kind: 'invalid', message: DEEP_RESEARCH_INVALID_LINK_MESSAGE };
  }
  if (!restore) return { kind: 'idle' };
  if (!options.activeThreadId) return { kind: 'wait_for_thread' };
  return { kind: 'open_thread', taskId: restore.taskId };
};

export type DeepResearchUrlSlice = {
  open: boolean;
  taskId: string | null;
};

/** Deep Research view param without a resolvable thread should fail closed immediately. */
export const deepResearchBootstrapForSearch = (
  search: string,
): { slice: DeepResearchUrlSlice; restore: 'invalid' } | null => {
  const link = parseDeepResearchWorkspaceDeepLink(search);
  if (!link || link.valid) return null;
  return {
    slice: { open: true, taskId: null },
    restore: 'invalid',
  };
};

export type ChatSurfaceWithoutThread =
  | { kind: 'deep_research_error'; message: string }
  | { kind: 'no_thread_selected' };

/** Matches ChatInterface empty-home vs invalid deep-research link surfaces. */
export const chatSurfaceWithoutActiveThread = (
  deepResearchOpen: boolean,
  deepResearchUrlRestoreError: string | null,
): ChatSurfaceWithoutThread => {
  if (deepResearchOpen && deepResearchUrlRestoreError) {
    return { kind: 'deep_research_error', message: deepResearchUrlRestoreError };
  }
  return { kind: 'no_thread_selected' };
};