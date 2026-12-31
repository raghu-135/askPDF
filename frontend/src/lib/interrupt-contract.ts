import type { AgentRunPendingInterrupt, AgentRunPendingInterruptResponseOperation, AgentRunResumeAction } from './api';

export type RuntimeInterruptResponseOperation = AgentRunPendingInterruptResponseOperation;

export type InterruptKind = 'approval' | 'interrupt' | 'pause';

export type InterruptContractValidity =
  | { valid: true; responseOperation: RuntimeInterruptResponseOperation }
  | { valid: false; code: 'interrupt_contract_invalid' | 'interrupt_response_operation_invalid' };

const RESPONSE_OPERATIONS = new Set<RuntimeInterruptResponseOperation>([
  'run.resume',
  'run.approval.respond',
  'task.budget_review.respond',
  'task.plan_review.respond',
  'task.result_review.respond',
]);

const INTERRUPT_KINDS = new Set<InterruptKind>(['approval', 'interrupt', 'pause']);

const TYPE_OPERATION_PAIRS: Record<string, ReadonlySet<RuntimeInterruptResponseOperation>> = {
  tool_approval: new Set(['run.resume', 'run.approval.respond']),
  task_pause: new Set(['run.resume']),
  task_step_failure: new Set(['run.resume']),
  plan_review: new Set(['task.plan_review.respond']),
  budget_review: new Set(['task.budget_review.respond']),
  incomplete_result_review: new Set(['task.result_review.respond']),
  human_review: new Set(['run.resume']),
  option_review: new Set(['run.resume']),
  final_answer_review: new Set(['run.resume']),
  hitl_gate: new Set(['run.resume']),
  approval: new Set(['run.resume']),
  plan_approval: new Set(['run.resume']),
};

const INTERRUPT_STATUSES = new Set(['pending', 'resumed', 'rejected', 'expired']);

function allowedOperationsForType(interruptType: string): ReadonlySet<RuntimeInterruptResponseOperation> | null {
  return TYPE_OPERATION_PAIRS[interruptType] ?? null;
}

export function classifyPendingInterrupt(
  pending: AgentRunPendingInterrupt | null | undefined,
): InterruptContractValidity {
  if (!pending) return { valid: false, code: 'interrupt_contract_invalid' };
  const interruptId = String(pending.interrupt_id || '').trim();
  const interruptType = String(pending.type || '').trim();
  const kind = String(pending.kind || '').trim() as InterruptKind;
  const responseOperation = pending.response_operation;
  if (!interruptId || !interruptType) {
    return { valid: false, code: 'interrupt_contract_invalid' };
  }
  if (!INTERRUPT_KINDS.has(kind)) {
    return { valid: false, code: 'interrupt_contract_invalid' };
  }
  const status = String(pending.status || '').trim();
  if (!INTERRUPT_STATUSES.has(status)) {
    return { valid: false, code: 'interrupt_contract_invalid' };
  }
  const legalType = allowedOperationsForType(interruptType);
  if (!legalType) {
    return { valid: false, code: 'interrupt_contract_invalid' };
  }
  const allowed = pending.allowed_actions;
  if (!Array.isArray(allowed) || !allowed.length || !allowed.every((item) => typeof item === 'string' && item)) {
    return { valid: false, code: 'interrupt_contract_invalid' };
  }
  const resumeVersion = Number(pending.resume_version);
  if (!Number.isInteger(resumeVersion) || resumeVersion < 1) {
    return { valid: false, code: 'interrupt_contract_invalid' };
  }
  if (typeof responseOperation !== 'string' || !RESPONSE_OPERATIONS.has(responseOperation as RuntimeInterruptResponseOperation)) {
    return { valid: false, code: 'interrupt_response_operation_invalid' };
  }
  if (!legalType.has(responseOperation as RuntimeInterruptResponseOperation)) {
    return { valid: false, code: 'interrupt_contract_invalid' };
  }
  return { valid: true, responseOperation: responseOperation as RuntimeInterruptResponseOperation };
}

export type DeepResearchInterruptPanel =
  | 'invalid'
  | 'task_pause'
  | 'plan_review'
  | 'budget_review'
  | 'result_review'
  | 'human_review';

export function deepResearchInterruptPanel(
  pending: AgentRunPendingInterrupt | null | undefined,
): DeepResearchInterruptPanel {
  const contract = classifyPendingInterrupt(pending);
  if (!contract.valid) return 'invalid';
  if (pending?.type === 'task_pause' || pending?.type === 'task_step_failure') return 'task_pause';
  if (contract.responseOperation === 'task.plan_review.respond') return 'plan_review';
  if (contract.responseOperation === 'task.budget_review.respond') return 'budget_review';
  if (contract.responseOperation === 'task.result_review.respond') return 'result_review';
  return 'human_review';
}

export function isTaskPauseInterrupt(pending: AgentRunPendingInterrupt | null | undefined): boolean {
  return deepResearchInterruptPanel(pending) === 'task_pause';
}

export function isToolApprovalInterrupt(
  pending: { type?: string | null } | null | undefined,
): boolean {
  return pending?.type === 'tool_approval';
}

export function chatToolApprovalUsesComposerSheet(
  pending: AgentRunPendingInterrupt | null | undefined,
): boolean {
  const contract = classifyPendingInterrupt(pending);
  return contract.valid && pending?.type === 'tool_approval';
}

export function composerHumanReviewPending(
  pending: AgentRunPendingInterrupt | null | undefined,
): boolean {
  const contract = classifyPendingInterrupt(pending);
  return contract.valid && pending?.type !== 'tool_approval';
}

export function chatHumanReviewUsesStackedDecisionLayout(
  pending: AgentRunPendingInterrupt | null | undefined,
): boolean {
  return composerHumanReviewPending(pending);
}

export function chatToolApprovalReplacesComposer(
  pending: AgentRunPendingInterrupt | null | undefined,
): boolean {
  return chatToolApprovalUsesComposerSheet(pending);
}

export function shouldDismissToolApprovalOnAction(
  pending: AgentRunPendingInterrupt | null | undefined,
): boolean {
  return chatToolApprovalUsesComposerSheet(pending);
}

export function humanReviewAllowedActions(
  pending: AgentRunPendingInterrupt,
): Set<AgentRunResumeAction | string> {
  return new Set(Array.isArray(pending.allowed_actions) ? pending.allowed_actions.map(String) : []);
}
