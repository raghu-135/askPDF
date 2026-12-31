import test from 'node:test';
import assert from 'node:assert/strict';

import { AgentRunResumeActionValue } from '../src/lib/enums.ts';
import { buildDeepResearchTaskPanelResumePayload } from '../src/lib/deep-research-task-panel-resume.ts';
import { isTaskPauseInterrupt } from '../src/lib/interrupt-contract.ts';

test('task step failure interrupt is a task pause with retry and cancel resume actions', () => {
  const pending = {
    interrupt_id: 'int-step-failure-1',
    type: 'task_step_failure',
    kind: 'pause',
    status: 'pending',
    response_operation: 'run.resume',
    resume_version: 1,
    allowed_actions: ['retry', 'cancel'],
    step_failure: {
      step_kind: 'model_step',
      step_id: 'deep_task_planner',
      error_code: 'model_output_retries_exhausted',
      error_message: 'validation failed',
      attempts: [{ attempt: 1, validation_errors: ['route is required'] }],
    },
  };
  assert.equal(isTaskPauseInterrupt(pending), true);
  assert.deepEqual(pending.allowed_actions, ['retry', 'cancel']);
  assert.equal(pending.step_failure.step_kind, 'model_step');
});

test('step failure Retry and Cancel build run.resume payloads for the task panel', () => {
  const pending = {
    interrupt_id: 'int-step-failure-1',
    resume_token: 'resume-tok',
    resume_version: 1,
  };
  const retryBody = buildDeepResearchTaskPanelResumePayload(
    pending,
    AgentRunResumeActionValue.Retry,
    'thread-abc',
  );
  assert.equal(retryBody.action, 'retry');
  assert.equal(retryBody.interrupt_id, 'int-step-failure-1');
  assert.equal(retryBody.resume_token, 'resume-tok');
  assert.equal(retryBody.thread_id, 'thread-abc');
  assert.deepEqual(retryBody.client_metadata, { source: 'deep_research_task_panel' });

  const cancelBody = buildDeepResearchTaskPanelResumePayload(
    pending,
    AgentRunResumeActionValue.Cancel,
    'thread-abc',
  );
  assert.equal(cancelBody.action, 'cancel');
});
