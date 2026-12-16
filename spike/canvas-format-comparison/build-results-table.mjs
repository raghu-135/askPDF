#!/usr/bin/env node
/** Aggregate results/latest.json into markdown table rows for the research doc. */
import fs from 'node:fs';
import path from 'node:path';
import { SPIKE_ROOT } from './format-lib/shared.mjs';

const p = path.join(SPIKE_ROOT, 'results/latest.json');
const data = JSON.parse(fs.readFileSync(p, 'utf8'));
const rows = (data.results || []).filter((r) => !r.error);

const by = new Map();
for (const r of rows) {
  const k = `${r.model}|${r.format}`;
  const slot = by.get(k) || {
    model: r.model,
    tier: r.tier,
    format: r.format,
    n: 0,
    vPass: 0,
    render: 0,
    cite: 0,
    strPass: 0,
    rwPass: 0,
    latSum: 0,
  };
  slot.n++;
  if (r.generate?.validatorPass) slot.vPass++;
  if (r.generate?.renderOk) slot.render++;
  if (r.generate?.citeOk) slot.cite++;
  if (r.strReplace?.validatorPass) slot.strPass++;
  if (r.rewrite?.validatorPass) slot.rwPass++;
  slot.latSum += r.generate?.latencyMs || 0;
  by.set(k, slot);
}

const primary = [...by.values()].filter((x) => x.tier !== 'reference');
const reference = [...by.values()].filter((x) => x.tier === 'reference');

function mdRow(s) {
  const pct = (a, n) => (n ? `${Math.round((100 * a) / n)}%` : '—');
  return `| ${s.model} | ${s.format} | ${pct(s.vPass, s.n)} | ${pct(s.render, s.n)} | ${pct(s.cite, s.n)} | ${pct(s.strPass, s.n)} | ${pct(s.rwPass, s.n)} | ${s.n ? Math.round(s.latSum / s.n) : '—'} |`;
}

const lines = [
  '| Model | Format | Val pass (gen) | Render OK | Cite OK | str_replace | rewrite | Avg gen ms |',
  '| --- | --- | --- | --- | --- | --- | --- | --- |',
  ...primary.sort((a, b) => a.model.localeCompare(b.model) || a.format.localeCompare(b.format)).map(mdRow),
];

if (reference.length) {
  lines.push('', '**Reference only (not weighted in recommendation):**', '');
  lines.push('| Model | Format | Val pass (gen) | Render OK | Cite OK | str_replace | rewrite | Avg gen ms |');
  lines.push('| --- | --- | --- | --- | --- | --- | --- | --- |');
  lines.push(...reference.map(mdRow));
}

const out = {
  stats: data.stats,
  status: data.status,
  markdownTable: lines.join('\n'),
  formatScores: aggregateByFormat(primary),
};

function aggregateByFormat(primaryRows) {
  const f = new Map();
  for (const s of primaryRows) {
    const slot = f.get(s.format) || { format: s.format, n: 0, score: 0 };
    slot.n += s.n;
    slot.score += s.vPass + s.render + s.cite + s.strPass + s.rwPass;
    f.set(s.format, slot);
  }
  return [...f.values()]
    .map((x) => ({
      format: x.format,
      avgPassRate: x.n ? x.score / (x.n * 5) : 0,
    }))
    .sort((a, b) => b.avgPassRate - a.avgPassRate);
}

console.log(JSON.stringify(out, null, 2));
fs.writeFileSync(path.join(SPIKE_ROOT, 'results/aggregate.json'), JSON.stringify(out, null, 2));