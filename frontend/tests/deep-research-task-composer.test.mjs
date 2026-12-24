import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

const panelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/DeepResearchTaskPanel.tsx'),
  'utf8',
);

test('DeepResearchTaskPanel exposes Steer only (no legacy run verb composers)', () => {
  assert.doesNotMatch(panelSource, /run\.send_followup/);
  assert.doesNotMatch(panelSource, /run\.interrupt_with_input/);
  assert.doesNotMatch(panelSource, /run\.steer_live/);
  assert.doesNotMatch(panelSource, /sendAgentRunFollowup/);
  assert.doesNotMatch(panelSource, /interruptAgentRunWithInput/);
  assert.doesNotMatch(panelSource, /steerAgentRunLive/);
  assert.match(panelSource, /submitAgentTaskCourseCorrection/);
  assert.match(panelSource, /submitAgentTaskTurn/);
  assert.match(panelSource, /label="Steer"/);
  assert.match(panelSource, /\['queued', 'running'\]\.includes\(task\.status\)/);
  assert.match(panelSource, /courseCorrectionAvailability\.enabled/);
});

test('DeepResearchTaskPanel renders browser access control hooks', () => {
  assert.match(panelSource, /renderBrowserControl/);
  assert.match(panelSource, /browserAccessField/);
  assert.match(panelSource, /does not allow the browser agent/);
});

test('DeepResearchTaskPanel locks configuration when a task record exists', () => {
  assert.match(panelSource, /const frozen = Boolean\(task\)/);
  assert.match(
    panelSource,
    /Model, agent, context window, context budget, web search, and browser access are locked for this task/,
  );
});