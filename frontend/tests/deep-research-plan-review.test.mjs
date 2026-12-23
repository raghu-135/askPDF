import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

const panelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/DeepResearchTaskPanel.tsx'),
  'utf8',
);
const planPanelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/conversation/DeepResearchPlanReviewPanel.tsx'),
  'utf8',
);

test('plan review uses product endpoint instead of resumeAgentRun', () => {
  assert.match(panelSource, /task\.plan_review\.respond/);
  assert.match(planPanelSource, /respondToAgentTaskPlanReview/);
  assert.doesNotMatch(planPanelSource, /resumeAgentRun/);
});