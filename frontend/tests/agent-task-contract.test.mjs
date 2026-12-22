import assert from 'node:assert/strict';
import test from 'node:test';

import { isAgentTaskContractInvalid, validateAgentTaskContract } from '../src/lib/agent-task-contract.ts';

test('validateAgentTaskContract flags missing llm_model', () => {
  const error = validateAgentTaskContract({
    id: 'task-1',
    thread_id: 'thread-1',
    workflow_id: 'deep_research_agent',
    objective: 'Research',
    status: 'completed',
    version: 1,
    configuration: {
      context_window: 32768,
      web_search_mode: 'off',
      browser_access_mode: 'off',
    },
  });
  assert.ok(error);
  assert.ok(error.missing_fields?.includes('configuration.llm_model'));
});

test('isAgentTaskContractInvalid is true without API contract_status when local validation fails', () => {
  assert.equal(isAgentTaskContractInvalid({
    id: 'task-1',
    thread_id: 'thread-1',
    workflow_id: 'deep_research_agent',
    objective: 'Research',
    status: 'completed',
    version: 1,
    configuration: {},
  }), true);
});