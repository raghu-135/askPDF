import type { DeepResearchWorkspaceUrlState } from './workspace-deep-link.ts';

export type ThreadUrlBootstrapResult =
  | { status: 'opened' }
  | { status: 'failed'; restore: 'invalid' | null };

export const bootstrapThreadWorkspaceUrl = async <Thread>(options: {
  threadId: string;
  deepResearchFromUrl: DeepResearchWorkspaceUrlState | null;
  getThread: (threadId: string) => Promise<Thread>;
  handleThreadSelect: (thread: Thread) => Promise<void>;
}): Promise<ThreadUrlBootstrapResult> => {
  try {
    const thread = await options.getThread(options.threadId);
    await options.handleThreadSelect(thread);
    return { status: 'opened' };
  } catch {
    return {
      status: 'failed',
      restore: options.deepResearchFromUrl?.open ? 'invalid' : null,
    };
  }
};