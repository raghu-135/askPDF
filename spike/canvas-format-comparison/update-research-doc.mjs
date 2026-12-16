#!/usr/bin/env node
import fs from 'fs';
import path from 'path';
import { SPIKE_ROOT, REPO_ROOT } from './format-lib/shared.mjs';
import { execSync } from 'node:child_process';

const docPath = path.join(REPO_ROOT, 'docs/research/canvas-format-for-free-models.md');
execSync('node build-results-table.mjs', { cwd: SPIKE_ROOT, stdio: 'inherit' });
execSync('node build-head-to-head.mjs', { cwd: SPIKE_ROOT, stdio: 'inherit' });

const latest = JSON.parse(fs.readFileSync(path.join(SPIKE_ROOT, 'results/latest.json'), 'utf8'));
const agg = JSON.parse(fs.readFileSync(path.join(SPIKE_ROOT, 'results/aggregate.json'), 'utf8'));
const ab = JSON.parse(fs.readFileSync(path.join(SPIKE_ROOT, 'results/head-to-head-ab.json'), 'utf8'));

const museRows = (latest.results || []).filter((r) => r.model?.includes('muse-ember'));
const museUnavailable = museRows.filter((r) => r.error?.includes('unavailable') || r.rateLimited);
const museNote =
  museRows.length === 0
    ? '_Muse Ember cells not run yet._'
    : museUnavailable.length
      ? `Muse Ember: ${museUnavailable.length} cell(s) recorded unavailable or rate-limited (no substitute model).`
      : `Muse Ember: ${museRows.length} cells completed.`;

const tableSection = `### 4.1 Live results (primary + open reference tiers)

${agg.markdownTable}

**OpenRouter:** ${latest.stats?.requests ?? 0} requests, ~$${(latest.stats?.estimatedUsd ?? 0).toFixed(4)} estimated spend, ${latest.stats?.errors429 ?? 0} HTTP 429 backoffs. Key source: ${latest.keySource || 'unknown'}.

${museNote}

### 4.2 Finalists head-to-head — Format A (TSX) vs Format B (HTML)

Same prompts, tasks, and edit tests; aggregate over primary-tier models (excludes particle/mistral reference).

| Metric | TSX (A) | HTML (B) |
| --- | --- | --- |
| Cells | ${ab.tsx.n} | ${ab.html.n} |
| Validator pass (gen) | ${ab.tsx.n ? Math.round((100 * ab.tsx.validatorPass) / ab.tsx.n) : '—'}% | ${ab.html.n ? Math.round((100 * ab.html.validatorPass) / ab.html.n) : '—'}% |
| Render OK (gen) | ${ab.tsx.n ? Math.round((100 * ab.tsx.renderOk) / ab.tsx.n) : '—'}% | ${ab.html.n ? Math.round((100 * ab.html.renderOk) / ab.html.n) : '—'}% |
| Cite OK | ${ab.tsx.n ? Math.round((100 * ab.tsx.citeOk) / ab.tsx.n) : '—'}% | ${ab.html.n ? Math.round((100 * ab.html.citeOk) / ab.html.n) : '—'}% |
| str_replace pass | ${ab.tsx.n ? Math.round((100 * ab.tsx.strReplace) / ab.tsx.n) : '—'}% | ${ab.html.n ? Math.round((100 * ab.html.strReplace) / ab.html.n) : '—'}% |
| rewrite pass | ${ab.tsx.n ? Math.round((100 * ab.tsx.rewrite) / ab.tsx.n) : '—'}% | ${ab.html.n ? Math.round((100 * ab.html.rewrite) / ab.html.n) : '—'}% |
| Avg gen latency (ms) | ${ab.tsx.avgGenMs ?? '—'} | ${ab.html.avgGenMs ?? '—'} |
| Composite pass rate | ${(ab.tsxPassRate * 100).toFixed(1)}% | ${(ab.htmlPassRate * 100).toFixed(1)}% |

**Head-to-head winner (composite):** \`${ab.winner}\` (TSX vs HTML on live cells).`;

const formats = agg.formatScores || [];
const top = formats[0];
let rec = `**Live data (primary tiers):** composite pass rates — `;
rec += formats.map((f) => `${f.format} ${(f.avgPassRate * 100).toFixed(1)}%`).join(', ');
rec += `. A vs B finalist comparison favors **${ab.winner === 'tsx' ? 'Format A (TSX + fixed kit)' : 'Format B (single-file HTML + kit)'}** on composite pass rate (${(Math.max(ab.tsxPassRate, ab.htmlPassRate) * 100).toFixed(1)}% vs ${(Math.min(ab.tsxPassRate, ab.htmlPassRate) * 100).toFixed(1)}%). `;
if (top?.format === 'mdx') {
  rec += `Overall format leader across all primary cells is **MDX (C)** (${(top.avgPassRate * 100).toFixed(1)}%); use MDX-shaped prompts or treat **${ab.winner}** as the iframe finalists pair for phase 2. `;
}
rec += `Include **meta/muse-ember-1.1:free** in production evals when OpenRouter rate limits allow (design-leaderboard strength). Format D (Markdown+JSON) remains the repair/fallback path.`;

let doc = fs.readFileSync(docPath, 'utf8');
doc = doc.replace(
  /## Executive recommendation[\s\S]*?---\n\n## 1\. Desk research/,
  `## Executive recommendation\n\n${rec}\n\n---\n\n## 1. Desk research`,
);
doc = doc.replace(
  /## 4\. Live OpenRouter benchmark[\s\S]*?## 5\. Failure modes/,
  `## 4. Live OpenRouter benchmark\n\n| Item | Result |\n| --- | --- |\n| \`OPENROUTER_API_KEY\` in VM env | ${latest.openRouterKeyEnv ? 'set' : 'not set'} |\n| API key used | \`${latest.keySource || 'OPENAI_API_KEY (process tree)'}\` |\n| Run status | \`${latest.status || 'unknown'}\` |\n| OpenRouter requests | **${latest.stats?.requests ?? 0}** |\n| Estimated spend | **~$${(latest.stats?.estimatedUsd ?? 0).toFixed(4)}** |\n\n${tableSection}\n\n---\n\n## 5. Failure modes`,
);
fs.writeFileSync(docPath, doc);
console.log('Updated', docPath);