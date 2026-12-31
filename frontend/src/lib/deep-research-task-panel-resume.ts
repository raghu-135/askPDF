import type { AgentRunResumeAction } from './enums';
import type { AgentRunResumePayload } from './api';

export function buildDeepResearchTaskPanelResumePayload(
  pending: {
    interrupt_id: string;
    resume_token?: string | null;
    resume_version?: number;
  },
  action: AgentRunResumeAction,
  threadId: string,
): AgentRunResumePayload {
  return {
    action,
    interrupt_id: pending.interrupt_id,
    resume_token: pending.resume_token ?? undefined,
    resume_version: pending.resume_version,
    thread_id: threadId,
    client_metadata: { source: 'deep_research_task_panel' },
  };
}
