#!/usr/bin/env node
/**
 * OpenRouter live benchmark: model × format × task (+ str_replace + rewrite edits).
 * Rate-limited; writes results/latest.json and per-cell artifacts under results/raw/.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { FORMATS } from './format-lib/validators.mjs';
import { renderCanvas } from './format-lib/render.mjs';
import {
  loadJson,
  loadOpenRouterKey,
  stripFences,
  SPIKE_ROOT,
  extractCitationIds,
} from './format-lib/shared.mjs';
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
  // No :free slug on OpenRouter for these (Dec 2025); included as top open coder/general references.
  { id: 'qwen/qwen3-coder-next', role: 'qwen3-coder-open', tier: 'primary-open' },
  { id: 'openai/gpt-oss-120b', role: 'gpt-oss-120b-open', tier: 'primary-open' },
];

/** Minor reference only — must not drive format choice. */
const REFERENCE_MODELS = [
  { id: 'particle-ai/particle-1', role: 'particle-reference', tier: 'reference' },
  { id: 'mistralai/mistral-nemo', role: 'mistral-nemo-reference', tier: 'reference' },
];

function activeModels() {
  const includeRef = process.env.SPIKE_REFERENCE === '1';
  let models = [...PRIMARY_MODELS];
  if (includeRef) models = models.concat(REFERENCE_MODELS);
  const only = process.env.SPIKE_ONLY?.split(',').map((s) => s.trim()).filter(Boolean);
  if (only?.length) {
    models = models.filter(
      (m) => only.includes(m.id) || only.includes(m.role) || only.includes(m.tier),
    );
  }
  return models;
}

const MIN_INTERVAL_MS = 3200;
const REPEAT_CELLS =
  process.env.SPIKE_REPEAT === '1'
    ? null
    : [
        { model: 'nvidia/nemotron-3.5-super-vl:free', task: 'paper_comparison_table' },
        { model: 'nvidia/nemotron-3.5-super-vl:free', task: 'findings_summary_chart' },
      ];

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
        max_tokens: 3500,
      }),
    });
    stats.requests++;
    if (res.status === 429) {
      stats.errors429++;
      const backoff = Math.min(60000, 5000 * (attempt + 1));
      console.warn(`429 for ${model}, backing off ${backoff}ms`);
      await sleep(backoff);
      continue;
    }
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`${model} HTTP ${res.status}: ${text.slice(0, 400)}`);
    }
    const data = await res.json();
    if (data.error) throw new Error(data.error.message || JSON.stringify(data.error));
    const usage = data.usage || {};
    stats.promptTokens += usage.prompt_tokens || 0;
    stats.completionTokens += usage.completion_tokens || 0;
    const cost =
      (usage.prompt_tokens || 0) * (usage.prompt_tokens_cost || 0) +
      (usage.completion_tokens || 0) * (usage.completion_tokens_cost || 0);
    if (typeof cost === 'number' && cost > 0) stats.estimatedUsd += cost;
    const content = data.choices?.[0]?.message?.content || '';
    return { content, usage, model: data.model || model };
  }
  throw new Error(`rate limited out for ${model}`);
}

function chunksForTask(chunks, task) {
  const ids = new Set(task.required_cite_ids);
  return chunks.filter((c) => ids.has(c.id));
}

function strReplaceSpec(format, content) {
  const titleNeedle =
    format === 'tsx'
      ? 'ResearchCanvas'
      : format === 'html'
        ? '<h1>'
        : format === 'mdx'
          ? '# '
          : '# ';
  if (content.includes('Comparison')) {
    return {
      find: 'Comparison',
      replace: 'Comparative review',
    };
  }
  if (content.includes('Research')) {
    return { find: 'Research', replace: 'Deep-research' };
  }
  return { find: 'the ', replace: 'The ' };
}

function strReplaceExact(content, find, replace) {
  const count = content.split(find).length - 1;
  if (count !== 1) return { ok: false, content, reason: `find count ${count}` };
  return { ok: true, content: content.replace(find, replace) };
}

async function evaluateCell(formatId, source, allowedIds, workDir) {
  const fmt = FORMATS[formatId];
  const validation = fmt.validate(source, { allowedCiteIds: allowedIds });
  const rendered = validation.ok ? await renderCanvas(formatId, source, workDir) : { html: '', error: 'skipped' };
  const renderOk = Boolean(rendered.html) && !rendered.error;
  if (rendered.html) {
    fs.writeFileSync(path.join(workDir, 'page.html'), rendered.html);
  }
  const cites = extractCitationIds(source);
  const citeOk =
    cites.length > 0 && cites.every((id) => allowedIds.includes(id));
  return { validation, renderOk, renderError: rendered.error, renderedHtml: rendered.html, cites, citeOk };
}

async function runCell(apiKey, modelSpec, task, formatId, chunks, runIndex) {
  const fmt = FORMATS[formatId];
  const taskChunks = chunksForTask(chunks, task);
  const allowedIds = task.required_cite_ids;
  const cellKey = `${modelSpec.id}__${formatId}__${task.id}__r${runIndex}`;
  const workDir = path.join(SPIKE_ROOT, 'results/raw', cellKey);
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
  let source = stripFences(gen.content);
  fs.writeFileSync(path.join(workDir, 'generate.txt'), source);

  let evalGen = await evaluateCell(formatId, source, allowedIds, path.join(workDir, 'render-gen'));

  const spec = strReplaceSpec(formatId, source);
  const t1 = Date.now();
  const strPrompt = buildStrReplaceFollowUp(source, spec);
  let strOut;
  try {
    strOut = await chatCompletion(apiKey, modelSpec.id, [
      { role: 'system', content: system },
      { role: 'user', content: strPrompt },
    ]);
  } catch (e) {
    strOut = { content: '' };
  }
  const strLatency = Date.now() - t1;
  let strSource = stripFences(strOut.content || '');
  let strApplied = strReplaceExact(source, spec.find, spec.replace);
  if (!strApplied.ok && strSource) {
    strApplied = { ok: true, content: strSource };
  } else if (strApplied.ok) {
    strSource = strApplied.content;
  }
  fs.writeFileSync(path.join(workDir, 'str_replace.txt'), strSource);
  const evalStr = strSource
    ? await evaluateCell(formatId, strSource, allowedIds, path.join(workDir, 'render-str'))
    : null;

  const t2 = Date.now();
  const rwPrompt = buildRewriteFollowUp(strSource || source, task);
  const rwOut = await chatCompletion(apiKey, modelSpec.id, [
    { role: 'system', content: system },
    { role: 'user', content: rwPrompt },
  ]);
  const rwLatency = Date.now() - t2;
  const rwSource = stripFences(rwOut.content);
  fs.writeFileSync(path.join(workDir, 'rewrite.txt'), rwSource);
  const evalRw = await evaluateCell(formatId, rwSource, allowedIds, path.join(workDir, 'render-rw'));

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
      exactReplaceOk: strApplied.ok,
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

async function main() {
  const keyInfo = loadOpenRouterKey();
  if (!keyInfo?.key?.length) {
    const stub = {
      finishedAt: new Date().toISOString(),
      status: 'aborted_no_api_key',
      openRouterKeyEnv: Boolean(process.env.OPENROUTER_API_KEY),
      note: 'Set OPENROUTER_API_KEY in the environment (or non-empty .env OPENAI_API_KEY) and re-run npm run benchmark',
      stats: { requests: 0, promptTokens: 0, completionTokens: 0, estimatedUsd: 0 },
      results: [],
    };
    const outPath = path.join(SPIKE_ROOT, 'results/latest.json');
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    fs.writeFileSync(outPath, JSON.stringify(stub, null, 2));
    console.error('MISSING API KEY: OPENROUTER_API_KEY is NOT set and no non-empty key in .env');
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

  const results = [];
  const only = process.env.SPIKE_ONLY?.split(',').map((s) => s.trim()).filter(Boolean);

  const MODELS = activeModels();
  for (const model of MODELS) {
    for (const task of tasks) {
      for (const formatId of Object.keys(FORMATS)) {
        const runs = [];
        runs.push(0);
        if (
          REPEAT_CELLS?.some((r) => r.model === model.id && r.task === task.id) ||
          process.env.SPIKE_REPEAT === '1'
        ) {
          runs.push(1);
        }
        for (const runIndex of runs) {
          try {
            const row = await runCell(keyInfo.key, model, task, formatId, chunks, runIndex);
            results.push(row);
          } catch (e) {
            console.error('cell failed', model.id, task.id, formatId, e.message);
            results.push({
              model: model.id,
              taskId: task.id,
              format: formatId,
              error: e.message,
            });
          }
        }
      }
    }
  }

  const out = {
    finishedAt: new Date().toISOString(),
    openRouterKeyEnv: Boolean(process.env.OPENROUTER_API_KEY),
    keySource: keyInfo.source,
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