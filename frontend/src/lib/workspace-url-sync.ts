import { RESEARCH_CANVAS_TAB_ID } from './canvas-spec.ts';
import {
  WORKSPACE_DEEP_LINK_PARAMS,
  WORKSPACE_VIEW_DEEP_RESEARCH,
  type DeepResearchWorkspaceUrlState,
} from './workspace-deep-link.ts';

export type WorkspaceUrlSelection =
  | { scope: 'home' }
  | { scope: 'project'; projectId: string }
  | {
      scope: 'thread';
      threadId: string;
      projectId: string | null;
      canvasId: string | null;
      deepResearch: DeepResearchWorkspaceUrlState | null;
    };

export type WorkspaceUrlBootstrap =
  | { kind: 'project'; projectId: string }
  | {
      kind: 'thread';
      threadId: string;
      projectId: string | null;
      canvasId: string | null;
      deepResearch: DeepResearchWorkspaceUrlState | null;
    };

const normalizeSearch = (search: string): string => {
  if (!search || search === '?') return '';
  return search.startsWith('?') ? search : `?${search}`;
};

const parseParams = (search: string): URLSearchParams => {
  const raw = search.startsWith('?') ? search.slice(1) : search;
  return new URLSearchParams(raw);
};

export const workspaceUrlSelectionsEqual = (
  left: WorkspaceUrlSelection,
  right: WorkspaceUrlSelection,
): boolean => {
  if (left.scope !== right.scope) return false;
  if (left.scope === 'home' && right.scope === 'home') return true;
  if (left.scope === 'project' && right.scope === 'project') {
    return left.projectId === right.projectId;
  }
  if (left.scope === 'thread' && right.scope === 'thread') {
    return (
      left.threadId === right.threadId
      && (left.projectId ?? null) === (right.projectId ?? null)
      && (left.canvasId ?? null) === (right.canvasId ?? null)
      && (left.deepResearch?.open ?? false) === (right.deepResearch?.open ?? false)
      && (left.deepResearch?.taskId ?? null) === (right.deepResearch?.taskId ?? null)
    );
  }
  return false;
};

export const workspaceUrlSelectionFromSearch = (search: string): WorkspaceUrlSelection => {
  const params = parseParams(search);
  const threadId = params.get(WORKSPACE_DEEP_LINK_PARAMS.thread)?.trim() || null;
  const projectId = params.get(WORKSPACE_DEEP_LINK_PARAMS.project)?.trim() || null;
  const canvasId = params.get(WORKSPACE_DEEP_LINK_PARAMS.canvas)?.trim() || null;
  const view = params.get(WORKSPACE_DEEP_LINK_PARAMS.view)?.trim();
  const taskId = params.get(WORKSPACE_DEEP_LINK_PARAMS.task)?.trim() || null;

  if (threadId) {
    const deepResearch = view === WORKSPACE_VIEW_DEEP_RESEARCH
      ? { open: true as const, taskId }
      : null;
    return {
      scope: 'thread',
      threadId,
      projectId,
      canvasId,
      deepResearch,
    };
  }
  if (projectId) {
    return { scope: 'project', projectId };
  }
  return { scope: 'home' };
};

export const workspaceUrlBootstrapFromSearch = (
  search: string,
): WorkspaceUrlBootstrap | null => {
  const selection = workspaceUrlSelectionFromSearch(search);
  if (selection.scope === 'home') return null;
  if (selection.scope === 'project') {
    return { kind: 'project', projectId: selection.projectId };
  }
  return {
    kind: 'thread',
    threadId: selection.threadId,
    projectId: selection.projectId,
    canvasId: selection.canvasId,
    deepResearch: selection.deepResearch,
  };
};

export const workspaceUrlSearchFromSelection = (selection: WorkspaceUrlSelection): string => {
  if (selection.scope === 'home') return '';

  const params = new URLSearchParams();
  if (selection.scope === 'project') {
    params.set(WORKSPACE_DEEP_LINK_PARAMS.project, selection.projectId);
    return `?${params.toString()}`;
  }

  params.set(WORKSPACE_DEEP_LINK_PARAMS.thread, selection.threadId);
  if (selection.projectId) {
    params.set(WORKSPACE_DEEP_LINK_PARAMS.project, selection.projectId);
  }
  if (selection.canvasId) {
    params.set(WORKSPACE_DEEP_LINK_PARAMS.canvas, selection.canvasId);
  }
  if (selection.deepResearch?.open) {
    params.set(WORKSPACE_DEEP_LINK_PARAMS.view, WORKSPACE_VIEW_DEEP_RESEARCH);
    if (selection.deepResearch.taskId) {
      params.set(WORKSPACE_DEEP_LINK_PARAMS.task, selection.deepResearch.taskId);
    }
  }
  const serialized = params.toString();
  return serialized ? `?${serialized}` : '';
};

export const readWorkspaceUrlSelection = (): WorkspaceUrlSelection => {
  if (typeof window === 'undefined') return { scope: 'home' };
  return workspaceUrlSelectionFromSearch(window.location.search);
};

export const writeWorkspaceUrlSelection = (selection: WorkspaceUrlSelection): void => {
  if (typeof window === 'undefined') return;
  const current = readWorkspaceUrlSelection();
  if (workspaceUrlSelectionsEqual(current, selection)) return;

  const url = new URL(window.location.href);
  for (const key of Object.values(WORKSPACE_DEEP_LINK_PARAMS)) {
    url.searchParams.delete(key);
  }
  const nextSearch = workspaceUrlSearchFromSelection(selection);
  url.search = nextSearch.startsWith('?') ? nextSearch.slice(1) : nextSearch;
  const href = `${url.pathname}${url.search}${url.hash}`;
  if (`${url.pathname}${normalizeSearch(window.location.search)}${url.hash}` === href) {
    return;
  }
  window.history.replaceState(window.history.state, '', href);
};

export type WorkspaceUrlAppState = {
  activeProjectId: string | null;
  activeThreadId: string | null;
  threadProjectId: string | null;
  activeTabId: string | null;
  activeCanvasId: string | null;
  deepResearchOpen: boolean;
  deepResearchTaskId: string | null;
};

export const workspaceUrlSelectionFromAppState = (
  state: WorkspaceUrlAppState,
): WorkspaceUrlSelection => {
  if (state.activeThreadId) {
    return {
      scope: 'thread',
      threadId: state.activeThreadId,
      projectId: state.threadProjectId,
      canvasId: state.activeTabId === RESEARCH_CANVAS_TAB_ID ? state.activeCanvasId : null,
      deepResearch: state.deepResearchOpen
        ? { open: true, taskId: state.deepResearchTaskId }
        : null,
    };
  }
  if (state.activeProjectId) {
    return { scope: 'project', projectId: state.activeProjectId };
  }
  return { scope: 'home' };
};