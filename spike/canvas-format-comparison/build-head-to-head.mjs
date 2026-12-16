#!/usr/bin/env node
/** TSX (A) vs HTML (B) on identical prompts — aggregate from results/latest.json */
import fs from 'node:fs';
import path from 'node:path';
import { SPIKE_ROOT } from './format-lib/shared.mjs';

const data = JSON.parse(fs.readFileSync(path.join(SPIKE_ROOT, 'results/latest.json'), 'utf8'));
const rows = (data.results || []).filter((r) => !r.error && r.tier !== 'reference');

function agg(format) {
  const subset = rows.filter((r) => r.format === format);
  const n = subset.length;
  if (!n) return { format, n: 0 };
  const sum = (fn) => subset.reduce((a, r) => a + (fn(r) ? 1 : 0), 0);
  return {
    format,
    n,
    validatorPass: sum((r) => r.generate?.validatorPass),
    renderOk: sum((r) => r.generate?.renderOk),
    citeOk: sum((r) => r.generate?.citeOk),
    strReplace: sum((r) => r.strReplace?.validatorPass),
    rewrite: sum((r) => r.rewrite?.validatorPass),
    avgGenMs: Math.round(
      subset.reduce((a, r) => a + (r.generate?.latencyMs || 0), 0) / n,
    ),
  };
}

const tsx = agg('tsx');
const html = agg('html');
const score = (x) =>
  x.n ? (x.validatorPass + x.renderOk + x.citeOk + x.strReplace + x.rewrite) / (x.n * 5) : 0;

const out = {
  tsx,
  html,
  tsxPassRate: score(tsx),
  htmlPassRate: score(html),
  winner: score(tsx) >= score(html) ? 'tsx' : 'html',
};
const outPath = path.join(SPIKE_ROOT, 'results/head-to-head-ab.json');
fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));