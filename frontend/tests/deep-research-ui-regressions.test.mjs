import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import path from 'node:path';

const advancedSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/ThreadAdvancedSettingsSection.tsx'),
  'utf8',
);
const chatInterfaceSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/ChatInterface.tsx'),
  'utf8',
);
const panelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/DeepResearchTaskPanel.tsx'),
  'utf8',
);
const planReviewSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/conversation/DeepResearchPlanReviewPanel.tsx'),
  'utf8',
);

test('Advanced settings accordion summary does not nest interactive buttons', () => {
  const summaryBlock = advancedSource.slice(
    advancedSource.indexOf('<AccordionSummary'),
    advancedSource.indexOf('</AccordionSummary>') + '</AccordionSummary>'.length,
  );
  assert.doesNotMatch(summaryBlock, /<IconButton/);
  assert.doesNotMatch(summaryBlock, /<Button/);
});

test('Deep Research URL slice is reported to the workspace URL sync layer', () => {
  assert.match(chatInterfaceSource, /onDeepResearchUrlSliceChange\?\./);
  assert.match(chatInterfaceSource, /taskId: deepResearchOpen \? deepResearchTaskId : null/);
});

test('Deep Research playback publishing guards unchanged playback keys', () => {
  assert.match(panelSource, /chatPlaybackSourceKeyRef/);
  assert.match(panelSource, /chatPlaybackSourceKeyRef\.current !== nextPlaybackKey/);
});

test('plan review editor ignores polled plan object identity churn', () => {
  assert.match(planReviewSource, /syncedPlanKeyRef/);
  assert.match(planReviewSource, /syncedPlanKeyRef\.current === planKey/);
});