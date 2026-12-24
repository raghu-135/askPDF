import { RESEARCH_CANVAS_TAB_ID } from './canvas-spec.ts';

export const WORKSPACE_DEEP_LINK_PARAMS = {
  project: 'project',
  thread: 'thread',
  canvas: 'canvas',
  view: 'view',
  task: 'task',
} as const;

export const WORKSPACE_VIEW_DEEP_RESEARCH = 'deep_research';

export type CanvasWorkspaceDeepLink = {
  projectId?: string | null;
  threadId: string;
  canvasId: string;
};

export const buildCanvasWorkspaceDeepLink = ({
  threadId,
  projectId,
  canvasId,
  origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000',
  pathname = typeof window !== 'undefined' ? window.location.pathname : '/',
}: {
  threadId: string;
  canvasId: string;
  projectId?: string | null;
  origin?: string;
  pathname?: string;
}): string => {
  const url = new URL(pathname, origin);
  url.search = '';
  url.searchParams.set(WORKSPACE_DEEP_LINK_PARAMS.thread, threadId);
  url.searchParams.set(WORKSPACE_DEEP_LINK_PARAMS.canvas, canvasId);
  if (projectId) {
    url.searchParams.set(WORKSPACE_DEEP_LINK_PARAMS.project, projectId);
  }
  return url.toString();
};

export const parseCanvasWorkspaceDeepLink = (
  search: string,
): CanvasWorkspaceDeepLink | null => {
  const params = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
  const threadId = params.get(WORKSPACE_DEEP_LINK_PARAMS.thread)?.trim();
  const canvasId = params.get(WORKSPACE_DEEP_LINK_PARAMS.canvas)?.trim();
  if (!threadId || !canvasId) return null;
  const projectId = params.get(WORKSPACE_DEEP_LINK_PARAMS.project)?.trim() || null;
  return { threadId, canvasId, projectId };
};

export const canvasDeepLinkResumeState = (canvasId: string) => ({
  tabId: RESEARCH_CANVAS_TAB_ID,
  documentId: null,
  traceId: null,
  canvasId,
});

export type DeepResearchWorkspaceDeepLink =
  | { valid: true; threadId: string; taskId: string | null }
  | { valid: false; reason: 'missing_thread' };

export const parseDeepResearchWorkspaceDeepLink = (
  search: string,
): DeepResearchWorkspaceDeepLink | null => {
  const params = new URLSearchParams(search.startsWith('?') ? search.slice(1) : search);
  const view = params.get(WORKSPACE_DEEP_LINK_PARAMS.view)?.trim();
  if (view !== WORKSPACE_VIEW_DEEP_RESEARCH) return null;
  const threadId = params.get(WORKSPACE_DEEP_LINK_PARAMS.thread)?.trim();
  if (!threadId) return { valid: false, reason: 'missing_thread' };
  const taskId = params.get(WORKSPACE_DEEP_LINK_PARAMS.task)?.trim() || null;
  return { valid: true, threadId, taskId };
};

export type DeepResearchWorkspaceUrlState = {
  open: boolean;
  taskId: string | null;
};

export const readDeepResearchWorkspaceUrlState = (): DeepResearchWorkspaceUrlState | null => {
  if (typeof window === 'undefined') return null;
  const link = parseDeepResearchWorkspaceDeepLink(window.location.search);
  if (!link || !link.valid) return null;
  return { open: true, taskId: link.taskId };
};

export const writeDeepResearchWorkspaceUrlState = (
  threadId: string,
  state: DeepResearchWorkspaceUrlState,
): void => {
  if (typeof window === 'undefined') return;
  const url = new URL(window.location.href);
  url.searchParams.set(WORKSPACE_DEEP_LINK_PARAMS.thread, threadId);
  if (state.open) {
    url.searchParams.set(WORKSPACE_DEEP_LINK_PARAMS.view, WORKSPACE_VIEW_DEEP_RESEARCH);
    if (state.taskId) url.searchParams.set(WORKSPACE_DEEP_LINK_PARAMS.task, state.taskId);
    else url.searchParams.delete(WORKSPACE_DEEP_LINK_PARAMS.task);
  } else {
    url.searchParams.delete(WORKSPACE_DEEP_LINK_PARAMS.view);
    url.searchParams.delete(WORKSPACE_DEEP_LINK_PARAMS.task);
  }
  const next = `${url.pathname}${url.search}${url.hash}`;
  window.history.replaceState(window.history.state, '', next);
};

export const stripDeepResearchWorkspaceDeepLink = (): void => {
  if (typeof window === 'undefined') return;
  const url = new URL(window.location.href);
  let changed = false;
  for (const key of [WORKSPACE_DEEP_LINK_PARAMS.view, WORKSPACE_DEEP_LINK_PARAMS.task] as const) {
    if (url.searchParams.has(key)) {
      url.searchParams.delete(key);
      changed = true;
    }
  }
  if (!changed) return;
  const next = `${url.pathname}${url.search}${url.hash}`;
  window.history.replaceState(window.history.state, '', next);
};

export const stripCanvasWorkspaceDeepLink = (): void => {
  if (typeof window === 'undefined') return;
  const url = new URL(window.location.href);
  let changed = false;
  for (const key of Object.values(WORKSPACE_DEEP_LINK_PARAMS)) {
    if (url.searchParams.has(key)) {
      url.searchParams.delete(key);
      changed = true;
    }
  }
  if (!changed) return;
  const next = `${url.pathname}${url.search}${url.hash}`;
  window.history.replaceState(window.history.state, '', next);
};