import assert from 'node:assert/strict';
import test from 'node:test';

import {
  isRunOwnedBySelectedTask,
  isTaskOwnedAgentRun,
  isTerminalAgentTaskEvent,
  mergeActiveAgentTaskRun,
  selectAgentTaskRunIndex,
  shouldPollAgentTask,
  shouldRefreshAgentTaskSummary,
  shouldRefreshAgentTaskTimeline,
  shouldSubscribeToAgentTaskEvents,
} from '../src/lib/deep-research-ui-state.ts';

test('new retry attempts select the active run so its approval is visible', () => {
  const runs = [{ id: 'failed-run' }, { id: 'active-run' }];
  assert.equal(
    selectAgentTaskRunIndex(
      { active_run_id: 'active-run', active_run: { id: 'active-run' } },
      runs,
      0,
      'failed-run',
    ),
    1,
  );
});

test('authoritative active-run state and binding replace a stale task run projection', () => {
  const interrupt = { interrupt_id: 'interrupt-1', status: 'pending', allowed_actions: ['approve', 'reject'] };
  const task = { status: 'awaiting_approval', active_run: { id: 'run-1', status: 'awaiting_human', runtime_binding_status: 'active', pending_interrupt: interrupt } };
  const runs = [{ id: 'run-1', status: 'queued', runtime_binding_status: 'unbound', pending_interrupt: null }, { id: 'run-0', status: 'failed' }];

  const merged = mergeActiveAgentTaskRun(task, runs);

  assert.equal(merged[0].status, 'awaiting_human');
  assert.equal(merged[0].pending_interrupt, interrupt);
  assert.equal(merged[0].runtime_binding_status, 'active');
  assert.equal(merged[1], runs[1]);
});

test('active tasks continue polling while terminal tasks stop', () => {
  for (const status of ['created', 'queued', 'running', 'pausing', 'paused', 'awaiting_approval', 'cancelling']) {
    assert.equal(shouldPollAgentTask({ status }), true, status);
  }
  for (const status of ['completed', 'failed', 'expired', 'cancelled', 'recovery_required']) {
    assert.equal(shouldPollAgentTask({ status }), false, status);
  }
});

test('Definitions stop event subscriptions at the shared terminal boundary', () => {
  for (const definitionId of ['deep_research_agent', 'hermes_rag_agent']) {
    const activeTask = { status: 'running', configuration: { definition_id: definitionId } };
    assert.equal(shouldSubscribeToAgentTaskEvents(activeTask, { status: 'running' }), true, definitionId);
    assert.equal(shouldSubscribeToAgentTaskEvents({ ...activeTask, status: 'completed' }, { status: 'running' }), false, definitionId);
    assert.equal(shouldSubscribeToAgentTaskEvents(activeTask, { status: 'completed' }), false, definitionId);
    assert.equal(shouldSubscribeToAgentTaskEvents({ ...activeTask, status: 'recovery_required' }, { status: 'recovery_required' }), false, definitionId);
  }
});

test('committed task terminal events are recognized without framework-specific payloads', () => {
  assert.equal(isTerminalAgentTaskEvent({ type: 'run.completed', terminal: true }), true);
  assert.equal(isTerminalAgentTaskEvent({ type: 'run.failed' }), true);
  assert.equal(isTerminalAgentTaskEvent({ type: 'run.cancelled' }), true);
  assert.equal(isTerminalAgentTaskEvent({ type: 'output.delta', terminal: false }), false);
});

test('terminal task events refresh the persisted timeline even when the run id is unchanged', () => {
  assert.equal(shouldRefreshAgentTaskTimeline({ type: 'task.completed', terminal: true }), true);
  assert.equal(shouldRefreshAgentTaskTimeline({ type: 'run.completed' }), true);
  assert.equal(shouldRefreshAgentTaskTimeline({ type: 'output.delta', terminal: false }), true);
  assert.equal(shouldRefreshAgentTaskTimeline({ type: 'todo.completed', terminal: false }), true);
  assert.equal(shouldRefreshAgentTaskTimeline({ type: 'task.plan', terminal: false }), true);
  assert.equal(shouldRefreshAgentTaskTimeline({ type: 'task.running', terminal: false }), false);
  assert.equal(shouldRefreshAgentTaskTimeline({ type: 'task.budget_updated' }), false);
});

test('todo and plan events refresh task counters without waiting for poll', () => {
  assert.equal(shouldRefreshAgentTaskSummary('todo.started'), true);
  assert.equal(shouldRefreshAgentTaskSummary('todo.completed'), true);
  assert.equal(shouldRefreshAgentTaskSummary('task.plan'), true);
  assert.equal(shouldRefreshAgentTaskSummary('task.budget_updated'), true);
  assert.equal(shouldRefreshAgentTaskSummary('output.delta'), false);
});

test('task-owned runs cannot use Debug Trace as an approval surface', () => {
  assert.equal(isTaskOwnedAgentRun({ id: 'run-1', task_id: 'task-1' }), true);
  assert.equal(isTaskOwnedAgentRun({ id: 'run-2', task_id: null }), false);
});

test('task navigation never combines the newly selected task with a stale run', () => {
  assert.equal(isRunOwnedBySelectedTask('task-b', { id: 'run-a', task_id: 'task-a' }), false);
  assert.equal(isRunOwnedBySelectedTask('task-b', { id: 'run-b', task_id: 'task-b' }), true);
  assert.equal(isRunOwnedBySelectedTask(null, { id: 'run-b', task_id: 'task-b' }), false);
});
