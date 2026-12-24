import assert from 'node:assert/strict';
import test from 'node:test';

import {
  classifyPendingInterrupt,
  deepResearchInterruptPanel,
  isTaskPauseInterrupt,
} from '../src/lib/interrupt-contract.ts';

const base = {
  interrupt_id: 'int-1',
  type: 'tool_approval',
  kind: 'approval',
  response_operation: 'run.resume',
  allowed_actions: ['approve'],
  resume_version: 1,
  status: 'pending',
};

test('classifyPendingInterrupt accepts legal pairs', () => {
  assert.equal(classifyPendingInterrupt(base).valid, true);
  assert.equal(
    classifyPendingInterrupt({ ...base, type: 'plan_review', response_operation: 'task.plan_review.respond' }).valid,
    true,
  );
});

test('classifyPendingInterrupt fails closed on mismatch and missing fields', () => {
  assert.equal(classifyPendingInterrupt({ ...base, response_operation: 'task.plan_review.respond' }).valid, false);
  assert.equal(classifyPendingInterrupt({ ...base, resume_version: 0 }).valid, false);
  assert.equal(classifyPendingInterrupt({ ...base, type: 'unknown_gate' }).valid, false);
  assert.equal(classifyPendingInterrupt({ ...base, status: '' }).valid, false);
  assert.equal(classifyPendingInterrupt(null).valid, false);
});

test('deep research pause is identified only by type', () => {
  assert.equal(isTaskPauseInterrupt({ ...base, type: 'task_pause' }), true);
  assert.equal(isTaskPauseInterrupt({ ...base, type: 'human_review', node_id: 'task_pause_gate' }), false);
  assert.equal(deepResearchInterruptPanel({ ...base, type: 'task_pause' }), 'task_pause');
});