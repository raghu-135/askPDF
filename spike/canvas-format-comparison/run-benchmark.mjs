#!/usr/bin/env node
/**
 * OpenRouter live benchmark: model × format × task (+ str_replace + rewrite edits).
 * Rate-limited; writes results/latest.json and per-cell artifacts under results/raw/.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { FORMATS } from './format-lib/validators.mjs';
import {
  loadJson,
  loadOpenRouterKey,
  SPIKE_ROOT,
} from './format-lib/shared.mjs';
import { extractAssistantText, chatCompletionExtraBody } from './format-lib/model-text.mjs';
import {
  evaluatePhase,
  normalizeModelSource,
  substantiveSource,
  strReplaceSpec,
  resolveStrReplaceSource,
  strReplaceExact,
} from './format-lib/evaluate.mjs';
import {
  formatSystemPrompt,
  buildUserPrompt,
  buildStrReplaceFollowUp,
  buildRewriteFollowUp,
} from './prompts/system-prompts.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

/** Primary: strongest current free / near-free open models (drives recommendation). */
const PRIMARY_MODELS = [
  { id: 'nvidia/nemotron-3.5-super-vl:free', role: 'askpdf-default-free', tier: 'primary' },
  { id: 'nvidia/nemotron-3-ultra-550b-a55b:free', role: 'nemotron-ultra-free', tier: 'primary' },
  { id: 'google/gemma-4-31b-it:free', role: 'gemma-31b-free', tier: 'primary' },
  { id: 'z-ai/glm-5.3:free', role: 'glm-53-free', tier: 'primary' },
  { id: 'nvidia/nemotron-3.5-lightning:free', role: 'nemotron-lightning-free', tier: 'primary' },
  {
    id: 'meta/muse-ember-1.1:free',
    role: 'muse-ember-design-free',
    tier: 'primary',
  },
  // No :free slug on OpenRouter for these (Dec 2025); included as top open coder/general references.
  { id: 'qwen/qwen3-coder-next', role: 'qwen3-coder-open', tier: 'primary-open' },
  { id: 'openai/gpt-oss-120b', role: 'gpt-oss-120b-open', tier: 'primary-open' },
];

/** Minor reference only — must not drive format choice. */
const REFERENCE_MODELS = [
  { id: 'particle-ai/particle-1', role: 'particle-reference', tier: 'reference' },
  { id: 'mistralai/mistral-nemo', role: 'mistral-nemo-reference', tier: 'reference' },
];

const MAX_BUDGET_USD = Number(process.env.SPIKE_MAX_USD || 1);

function activeModels() {
  const includeRef = process.env.SPIKE_REFERENCE !== '0';
  const skip = new Set(
    (process.env.SPIKE_SKIP_MODELS || '')
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean),
  );
  let models = [...PRIMARY_MODELS].filter((m) => !skip.has(m.id));
  if (includeRef) models = models.concat(REFERENCE_MODELS.filter((m) => !skip.has(m.id)));
  const only = process.env.SPIKE_ONLY?.split(',').map((s) => s.trim()).filter(Boolean);
  if (only?.length) {
    models = models.filter(
      (m) => only.includes(m.id) || only.includes(m.role) || only.includes(m.tier),
    );
  }
  return models;
}

/** 20 RPM ceiling (3s between requests). */
const MIN_INTERVAL_MS = Number(process.env.SPIKE_INTERVAL_MS || 3000);

function loadExistingResults() {
  const p = path.join(SPIKE_ROOT, 'results/latest.json');
  if (!fs.existsSync(p) || process.env.SPIKE_FRESH === '1') return { results: [], stats: null };
  try {
    const prev = JSON.parse(fs.readFileSync(p, 'utf8'));
    return { results: prev.results || [], stats: prev.stats || null };
  } catch {
    return { results: [], stats: null };
  }
}

function activeFormats() {
  const all = Object.keys(FORMATS);
  const filter = process.env.SPIKE_FORMATS?.split(',').map((s) => s.trim()).filter(Boolean);
  if (!filter?.length) return all;
  return all.filter((f) => filter.includes(f));
}
/** Each model×format×task run twice unless SPIKE_SINGLE=1 */
const DOUBLE_ALL_CELLS = process.env.SPIKE_SINGLE !== '1';

const stats = {
  requests: 0,
  promptTokens: 0,
  completionTokens: 0,
  estimatedUsd: 0,
  errors429: 0,
};

let lastRequestAt = 0;

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function throttle() {
  const now = Date.now();
  const wait = MIN_INTERVAL_MS - (now - lastRequestAt);
  if (wait > 0) await sleep(wait);
  lastRequestAt = Date.now();
}

async function chatCompletion(apiKey, model, messages) {
  await throttle();
  for (let attempt = 0; attempt < 5; attempt++) {
    const res = await fetch('https://openrouter.ai/api/v1/chat/completions', {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
        'HTTP-Referer': 'https://github.com/raghu-135/askPDF',
        'X-Title': 'askPDF canvas format spike',
      },
      body: JSON.stringify({
        model,
        messages,
        temperature: 0.2,
        max_tokens: 6000,
        ...chatCompletionExtraBody(model),
      }),
    });
    stats.requests++;
    if (res.status === 429) {
      stats.errors429++;
      const backoff = Math.min(120000, 8000 * (attempt + 1));
      stats.errors429++;
      console.warn(`429 for ${model}, backing off ${backoff}ms`);
      await sleep(backoff);
      continue;
    }
    if (!res.ok) {
      const text = await res.text();
      if (res.status === 404 || res.status === 402) {
        throw new Error(`model unavailable (${res.status}): ${model}`);
      }
      throw new Error(`${model} HTTP ${res.status}: ${text.slice(0, 400)}`);
    }
    const data = await res.json();
    if (data.error) throw new Error(data.error.message || JSON.stringify(data.error));
    const usage = data.usage || {};
    stats.promptTokens += usage.prompt_tokens || 0;
    stats.completionTokens += usage.completion_tokens || 0;
    let cost = 0;
    if (usage.cost != null) cost = Number(usage.cost);
    else if (data.total_cost != null) cost = Number(data.total_cost);
    else {
      cost =
        (usage.prompt_tokens || 0) * (usage.prompt_tokens_cost || 0) +
        (usage.completion_tokens || 0) * (usage.completion_tokens_cost || 0);
    }
    if (Number.isFinite(cost) && cost > 0) stats.estimatedUsd += cost;
    if (stats.estimatedUsd > MAX_BUDGET_USD) {
      throw new Error(`budget cap $${MAX_BUDGET_USD} exceeded ($${stats.estimatedUsd.toFixed(4)})`);
    }
    const content = extractAssistantText(data.choices?.[0]) || '';
    return { content, usage, model: data.model || model };
  }
  throw new Error(`rate limited out for ${model}`);
}

function chunksForTask(chunks, task) {
  const ids = new Set(task.required_cite_ids);
  return chunks.filter((c) => ids.has(c.id));
}

async function runCell(apiKey, modelSpec, task, formatId, chunks, runIndex) {
  const fmt = FORMATS[formatId];
  const taskChunks = chunksForTask(chunks, task);
  const allowedIds = task.required_cite_ids;
  const cellKey = `${modelSpec.id}__${formatId}__${task.id}__r${runIndex}`.replace(/\//g, '--');
  const workDir = path.join(SPIKE_ROOT, 'results/raw', cellKey);
  const summaryPath = path.join(workDir, 'summary.json');
  if (
    fs.existsSync(summaryPath) &&
    process.env.SPIKE_NO_RESUME !== '1' &&
    process.env.SPIKE_RERUN_EMPTY !== '1'
  ) {
    return JSON.parse(fs.readFileSync(summaryPath, 'utf8'));
  }
  fs.mkdirSync(workDir, { recursive: true });

  const system = formatSystemPrompt(formatId);
  const user = buildUserPrompt(task, taskChunks, formatId);
  const t0 = Date.now();
  let gen;
  try {
    gen = await chatCompletion(apiKey, modelSpec.id, [
      { role: 'system', content: system },
      { role: 'user', content: user },
    ]);
  } catch (e) {
    if (modelSpec.altId) {
      gen = await chatCompletion(apiKey, modelSpec.altId, [
        { role: 'system', content: system },
        { role: 'user', content: user },
      ]);
      modelSpec = { ...modelSpec, id: modelSpec.altId };
    } else throw e;
  }
  const genLatency = Date.now() - t0;
  let source = normalizeModelSource(gen.content, formatId);
  if (!substantiveSource(source, formatId)) {
    const retryGen = await chatCompletion(apiKey, modelSpec.id, [
      { role: 'system', content: system },
      { role: 'user', content: `${user}\n\nReminder: output ONLY the canvas file body. No analysis or preamble.` },
    ]);
    gen.usage = retryGen.usage;
    source = normalizeModelSource(retryGen.content, formatId);
  }
  if (!substantiveSource(source, formatId)) {
    throw new Error('empty or non-canvas model output');
  }
  fs.writeFileSync(path.join(workDir, 'generate.txt'), source);

  let evalGen = await evaluatePhase(formatId, source, allowedIds, path.join(workDir, 'render-gen'));
  source = evalGen.source || source;

  const spec = strReplaceSpec(source, task.title);
  const t1 = Date.now();
  let strOut = { content: '' };
  if (spec) {
    const strPrompt = buildStrReplaceFollowUp(source, spec);
    try {
      strOut = await chatCompletion(apiKey, modelSpec.id, [
        { role: 'system', content: system },
        { role: 'user', content: strPrompt },
      ]);
    } catch {
      strOut = { content: '' };
    }
  }
  const strLatency = Date.now() - t1;
  const strSource = resolveStrReplaceSource(source, spec, strOut.content || '', formatId);
  const exactReplaceOk = spec ? strReplaceExact(source, spec.find, spec.replace).ok : false;
  fs.writeFileSync(path.join(workDir, 'str_replace.txt'), strSource);
  const evalStr = strSource
    ? await evaluatePhase(formatId, strSource, allowedIds, path.join(workDir, 'render-str'))
    : null;

  const t2 = Date.now();
  const rwPrompt = buildRewriteFollowUp(strSource || source, task);
  const rwOut = await chatCompletion(apiKey, modelSpec.id, [
    { role: 'system', content: system },
    { role: 'user', content: rwPrompt },
  ]);
  const rwLatency = Date.now() - t2;
  const rwSource = normalizeModelSource(rwOut.content, formatId);
  fs.writeFileSync(path.join(workDir, 'rewrite.txt'), rwSource);
  const evalRw = await evaluatePhase(formatId, rwSource, allowedIds, path.join(workDir, 'render-rw'));

  const row = {
    cellKey,
    model: modelSpec.id,
    modelRole: modelSpec.role,
    tier: modelSpec.tier,
    format: formatId,
    formatLabel: fmt.label,
    taskId: task.id,
    runIndex,
    generate: {
      latencyMs: genLatency,
      usage: gen.usage,
      validatorPass: evalGen.validation.ok,
      validatorErrors: evalGen.validation.errors,
      renderOk: evalGen.renderOk,
      citeOk: evalGen.citeOk,
      citeIds: evalGen.cites,
    },
    strReplace: {
      latencyMs: strLatency,
      exactReplaceOk,
      skipped: !spec,
      validatorPass: evalStr?.validation.ok ?? false,
      renderOk: evalStr?.renderOk ?? false,
    },
    rewrite: {
      latencyMs: rwLatency,
      usage: rwOut.usage,
      validatorPass: evalRw.validation.ok,
      renderOk: evalRw.renderOk,
      citeOk: evalRw.citeOk,
    },
    workDir: path.relative(SPIKE_ROOT, workDir),
  };
  fs.writeFileSync(path.join(workDir, 'summary.json'), JSON.stringify(row, null, 2));
  console.log(
    `${cellKey} gen:${evalGen.validation.ok}/${evalGen.renderOk} str:${row.strReplace.validatorPass} rw:${evalRw.validation.ok}`,
  );
  return row;
}

function flushResults(partial) {
  const outPath = path.join(SPIKE_ROOT, 'results/latest.json');
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(partial, null, 2));
}

async function main() {
  const keyInfo = loadOpenRouterKey();
  if (keyInfo?.key?.length && !process.env.OPENAI_API_KEY?.trim()) {
    process.env.OPENAI_API_KEY = keyInfo.key;
  }
  if (!keyInfo?.key?.length) {
    console.error(
      'MISSING API KEY: set OPENAI_API_KEY or OPENROUTER_API_KEY (env, .env, or Cursor-injected parent). Use npm run benchmark (run-with-openai-key.sh).',
    );
    process.exit(2);
  }
  console.log(`Using API key from ${keyInfo.source} (OPENROUTER_API_KEY env: ${process.env.OPENROUTER_API_KEY ? 'set' : 'NOT set'})`);

  const chunksPath = path.join(SPIKE_ROOT, 'corpus/chunks.json');
  if (!fs.existsSync(chunksPath)) {
    console.log('Running corpus extraction...');
    await import('node:child_process').then(({ execSync }) =>
      execSync('python3 corpus/extract_corpus.py', { cwd: SPIKE_ROOT, stdio: 'inherit' }),
    );
  }
  const chunks = loadJson('corpus/chunks.json');
  const { tasks } = loadJson('corpus/tasks.json');

  const prior = loadExistingResults();
  const results = [...prior.results];
  const seen = new Set(results.map((r) => r.cellKey).filter(Boolean));
  if (prior.stats) {
    stats.requests = prior.stats.requests || 0;
    stats.promptTokens = prior.stats.promptTokens || 0;
    stats.completionTokens = prior.stats.completionTokens || 0;
    stats.estimatedUsd = prior.stats.estimatedUsd || 0;
    stats.errors429 = prior.stats.errors429 || 0;
  }

  const only = process.env.SPIKE_ONLY?.split(',').map((s) => s.trim()).filter(Boolean);
  const formatIds = activeFormats();
  const runMeta = {
    startedAt: new Date().toISOString(),
    openRouterKeyEnv: Boolean(process.env.OPENROUTER_API_KEY),
    keySource: keyInfo.source,
    status: 'running',
    formats: formatIds,
    headToHeadFinalists: ['tsx', 'html'],
    stats,
    results,
  };

  const MODELS = activeModels();
  outer: for (const model of MODELS) {
    for (const task of tasks) {
      for (const formatId of formatIds) {
        const runs = DOUBLE_ALL_CELLS ? [0, 1] : [0];
        for (const runIndex of runs) {
          if (stats.estimatedUsd > MAX_BUDGET_USD) {
            console.warn('Stopping: budget cap reached');
            break outer;
          }
          const cellKey = `${model.id}__${formatId}__${task.id}__r${runIndex}`.replace(/\//g, '--');
          const rerunEmpty = process.env.SPIKE_RERUN_EMPTY === '1';
          const workDir = path.join(SPIKE_ROOT, 'results/raw', cellKey);
          const genPath = path.join(workDir, 'generate.txt');
          const needsEmptyRerun =
            rerunEmpty &&
            (!fs.existsSync(genPath) || fs.readFileSync(genPath, 'utf8').trim().length === 0);
          if (seen.has(cellKey) && !needsEmptyRerun) continue;
          if (needsEmptyRerun) {
            const idx = results.findIndex((r) => r.cellKey === cellKey);
            if (idx >= 0) results.splice(idx, 1);
            seen.delete(cellKey);
          }
          try {
            const row = await runCell(keyInfo.key, model, task, formatId, chunks, runIndex);
            if (row.cellKey) seen.add(row.cellKey);
            const existing = results.findIndex((r) => r.cellKey === row.cellKey);
            if (existing >= 0) results[existing] = row;
            else results.push(row);
            runMeta.stats = { ...stats };
            runMeta.results = results;
            flushResults(runMeta);
          } catch (e) {
            if (String(e.message).includes('budget cap')) throw e;
            console.error('cell failed', model.id, task.id, formatId, e.message);
            if (String(e.message).includes('rate limited')) {
              await sleep(90000);
            }
            const errRow = {
              cellKey,
              model: model.id,
              taskId: task.id,
              format: formatId,
              runIndex,
              tier: model.tier,
              error: e.message,
              rateLimited: String(e.message).includes('rate limited'),
            };
            seen.add(cellKey);
            results.push(errRow);
            runMeta.stats = { ...stats };
            runMeta.results = results;
            flushResults(runMeta);
          }
        }
      }
    }
  }

  const out = {
    finishedAt: new Date().toISOString(),
    status: 'complete',
    openRouterKeyEnv: Boolean(process.env.OPENROUTER_API_KEY),
    keySource: keyInfo.source,
    formats: formatIds,
    headToHeadFinalists: ['tsx', 'html'],
    stats,
    results,
  };
  const outPath = path.join(SPIKE_ROOT, 'results/latest.json');
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
  console.log('Wrote', outPath, 'requests', stats.requests, 'tokens', stats.promptTokens + stats.completionTokens);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});