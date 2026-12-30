import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const panelSource = fs.readFileSync(
  path.join(process.cwd(), 'src/components/DeepResearchTaskPanel.tsx'),
  'utf8',
);

test('deep research panel references step failure pause copy', () => {
  assert.match(panelSource, /step failure|step_failure|Retry/i);
});