import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const panelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/DeepResearchTaskPanel.tsx'),
  'utf8',
);

test('deep research panel renders step failure pause with retry attempts', () => {
  assert.match(panelSource, /task_step_failure/);
  assert.match(panelSource, /Retry step/);
  assert.match(panelSource, /validation_errors/);
  assert.match(panelSource, /Attempt /);
});