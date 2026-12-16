#!/usr/bin/env node
/** List and re-run benchmark cells with empty/non-substantive generate.txt */
import { execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { SPIKE_ROOT } from './format-lib/shared.mjs';

const rawDir = path.join(SPIKE_ROOT, 'results/raw');
const keys = [];
for (const dir of fs.readdirSync(rawDir)) {
  const genPath = path.join(rawDir, dir, 'generate.txt');
  const summaryPath = path.join(rawDir, dir, 'summary.json');
  if (!fs.existsSync(summaryPath)) continue;
  const summary = JSON.parse(fs.readFileSync(summaryPath, 'utf8'));
  if (summary.error) continue;
  const gen = fs.existsSync(genPath) ? fs.readFileSync(genPath, 'utf8') : '';
  if (!gen.trim()) keys.push(summary.cellKey);
}
console.log('Cells to re-run:', keys.length);
if (!keys.length) process.exit(0);
execSync('npm run benchmark', {
  cwd: SPIKE_ROOT,
  stdio: 'inherit',
  env: {
    ...process.env,
    SPIKE_RERUN_EMPTY: '1',
    SPIKE_NO_RESUME: '1',
  },
});