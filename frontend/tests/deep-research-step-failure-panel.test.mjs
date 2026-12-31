import test from 'node:test';
import assert from 'node:assert/strict';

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
