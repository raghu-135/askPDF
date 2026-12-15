#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { SPIKE_ROOT } from './format-lib/shared.mjs';

const p = path.join(SPIKE_ROOT, 'results/latest.json');
if (!fs.existsSync(p)) {
  console.error('No results/latest.json');
  process.exit(1);
}
const { stats, results } = JSON.parse(fs.readFileSync(p, 'utf8'));

function agg(rows, tier) {
  const filtered = rows.filter((r) => !r.error && (!tier || r.modelRole?.includes(tier) || r.tier === tier));
  const by = new Map();
  for (const r of filtered) {
    const k = `${r.model}|${r.format}`;
    const slot = by.get(k) || { model: r.model, format: r.format, n: 0, vPass: 0, render: 0, cite: 0, strOk: 0, rwPass: 0 };
    slot.n++;
    if (r.generate?.validatorPass) slot.vPass++;
    if (r.generate?.renderOk) slot.render++;
    if (r.generate?.citeOk) slot.cite++;
    if (r.strReplace?.validatorPass) slot.strOk++;
    if (r.rewrite?.validatorPass) slot.rwPass++;
    by.set(k, slot);
  }
  return [...by.values()];
}

console.log(JSON.stringify({ stats, primary: agg(results), all: results.length }, null, 2));