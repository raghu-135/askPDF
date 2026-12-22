import type { AgentTaskStatus } from './api';

export type CanvasComposerSeedRoute = 'chat' | 'deep_research';

export function routeCanvasComposerSeed(deepResearchOpen: boolean): CanvasComposerSeedRoute {
  return deepResearchOpen ? 'deep_research' : 'chat';
}

export function shouldSeedChatComposer(deepResearchOpen: boolean): boolean {
  return !deepResearchOpen;
}

const TERMINAL_TASK_STATUSES = new Set<AgentTaskStatus>([
  'completed',
  'failed',
  'expired',
  'cancelled',
  'recovery_required',
]);

export type DeepResearchComposerSurface =
  | 'objective'
  | 'steer'
  | 'read_only_seed'
  | 'none';

export function deepResearchComposerSurface(options: {
  hasTask: boolean;
  taskStatus?: AgentTaskStatus | null;
  contractInvalid: boolean;
  reviewPanelOpen: boolean;
  steerVisible: boolean;
}): DeepResearchComposerSurface {
  if (options.contractInvalid) return 'none';
  if (!options.hasTask) return 'objective';
  if (options.reviewPanelOpen) return 'read_only_seed';
  if (options.taskStatus && TERMINAL_TASK_STATUSES.has(options.taskStatus)) return 'read_only_seed';
  if (options.steerVisible) return 'steer';
  if (options.taskStatus === 'awaiting_approval' || options.taskStatus === 'paused') {
    return 'read_only_seed';
  }
  return 'read_only_seed';
}

export function deepResearchReadOnlySeedHelperText(taskStatus?: AgentTaskStatus | null): string {
  if (!taskStatus) return 'Canvas follow-up is shown here until you start a Deep Research task.';
  if (taskStatus === 'completed') {
    return 'This task is complete. Start a new Deep Research task to ask a follow-up on this canvas.';
  }
  if (TERMINAL_TASK_STATUSES.has(taskStatus)) {
    return 'No further input is accepted on this task. Start a new Deep Research task to continue.';
  }
  if (taskStatus === 'awaiting_approval') {
    return 'Finish the review above before sending canvas follow-up input.';
  }
  if (taskStatus === 'paused') {
    return 'Resume or cancel the task from Actions before steering or follow-up input.';
  }
  return 'Input is read-only for this task state.';
}

export function deepResearchStateAfterThreadChange(
  previousThreadId: string | null | undefined,
  nextThreadId: string | null | undefined,
): { deepResearchOpen: false; deepResearchTaskId: null } | null {
  if (previousThreadId === nextThreadId) return null;
  return { deepResearchOpen: false, deepResearchTaskId: null };
}