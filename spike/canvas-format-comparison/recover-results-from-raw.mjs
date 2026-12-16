#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { SPIKE_ROOT } from './format-lib/shared.mjs';

const raw = path.join(SPIKE_ROOT, 'results/raw');
const results = [];
function walk(dir) {
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) walk(p);
    else if (ent.name === 'summary.json') {
      results.push(JSON.parse(fs.readFileSync(p, 'utf8')));
    }
  }
}
if (fs.existsSync(raw)) walk(raw);
results.sort((a, b) => (a.cellKey || '').localeCompare(b.cellKey || ''));
const out = {
  recoveredAt: new Date().toISOString(),
  status: 'recovered_partial',
  note: 'Rebuilt from results/raw/**/summary.json',
  stats: { requests: null, promptTokens: null, completionTokens: null, estimatedUsd: null },
  results,
};
fs.writeFileSync(path.join(SPIKE_ROOT, 'results/latest.json'), JSON.stringify(out, null, 2));
console.log('Recovered', results.length, 'cells');