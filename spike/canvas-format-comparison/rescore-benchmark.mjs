#!/usr/bin/env node
/** Re-grade saved artifacts under results/raw/ with current harness (no API calls). */
import fs from 'node:fs';
import path from 'node:path';
import { loadJson, SPIKE_ROOT } from './format-lib/shared.mjs';
import { rescoreCellArtifacts } from './format-lib/evaluate.mjs';

const latestPath = path.join(SPIKE_ROOT, 'results/latest.json');
const latest = JSON.parse(fs.readFileSync(latestPath, 'utf8'));
const { tasks } = loadJson('corpus/tasks.json');
const taskById = new Map(tasks.map((t) => [t.id, t]));

async function main() {
const before = snapshotMetrics(latest.results || []);

for (const row of latest.results || []) {
  if (row.error || !row.workDir) continue;
  const task = taskById.get(row.taskId);
  if (!task) continue;
  const { genEval, strEval, rwEval, exactReplaceOk, spec } = await rescoreCellArtifacts(
    row.workDir,
    task,
    row.format,
  );
  row.generate = {
    ...row.generate,
    validatorPass: genEval.validation.ok,
    validatorErrors: genEval.validation.errors,
    renderOk: genEval.renderOk,
    citeOk: genEval.citeOk,
    citeIds: genEval.cites,
  };
  row.strReplace = {
    ...row.strReplace,
    exactReplaceOk,
    skipped: !spec,
    validatorPass: strEval?.validation.ok ?? false,
    renderOk: strEval?.renderOk ?? false,
  };
  row.rewrite = {
    ...row.rewrite,
    validatorPass: rwEval.validation.ok,
    renderOk: rwEval.renderOk,
    citeOk: rwEval.citeOk,
  };
  const summaryPath = path.join(SPIKE_ROOT, row.workDir, 'summary.json');
  fs.writeFileSync(summaryPath, JSON.stringify(row, null, 2));
}

const after = snapshotMetrics(latest.results || []);
latest.rescore = {
  at: new Date().toISOString(),
  harnessVersion: 2,
  before,
  after,
};
latest.status = latest.status === 'running' ? 'complete' : latest.status;
fs.writeFileSync(latestPath, JSON.stringify(latest, null, 2));
console.log('Rescored', (latest.results || []).filter((r) => r.workDir).length, 'cells');
console.log(JSON.stringify({ before, after }, null, 2));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

function snapshotMetrics(results) {
  const rows = results.filter((r) => !r.error);
  const n = rows.length;
  const sum = (fn) => rows.reduce((a, r) => a + (fn(r) ? 1 : 0), 0);
  return {
    n,
    validatorPass: sum((r) => r.generate?.validatorPass),
    renderOk: sum((r) => r.generate?.renderOk),
    citeOk: sum((r) => r.generate?.citeOk),
    strReplace: sum((r) => r.strReplace?.validatorPass),
    rewrite: sum((r) => r.rewrite?.validatorPass),
  };
}