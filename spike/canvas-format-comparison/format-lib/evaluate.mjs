import fs from 'node:fs';
import path from 'node:path';
import { FORMATS } from './validators.mjs';
import { renderCanvas } from './render.mjs';
import { extractCitationIds, scoreCitationCoverage, SPIKE_ROOT } from './shared.mjs';
import { extractCanvasBody } from './model-text.mjs';

const MIN_SOURCE_CHARS = 80;

export function normalizeModelSource(raw, formatId) {
  return extractCanvasBody(typeof raw === 'string' ? raw : '', formatId);
}

export function substantiveSource(source, formatId) {
  const t = source.trim();
  if (t.length < MIN_SOURCE_CHARS) return false;
  if (formatId === 'tsx') return /export\s+default/.test(t) && /src_[a-z0-9_]+/i.test(t);
  if (formatId === 'html') {
    return /<(main|html|table|h1)\b/i.test(t) && /src_[a-z0-9_]+/i.test(t);
  }
  if (formatId === 'mdx') {
    return /^#\s+/m.test(t) && (/src_[a-z0-9_]+/i.test(t) || /<Cite\b/i.test(t));
  }
  if (formatId === 'md_json') {
    return /```askpdf/i.test(t) && /src_[a-z0-9_]+/i.test(t);
  }
  return /src_[a-z0-9_]+/i.test(t);
}

/** Pick a FIND string that appears exactly once in the canvas (fair str_replace target). */
export function strReplaceSpec(content, taskTitle) {
  const candidates = [];
  if (taskTitle && content.includes(taskTitle)) {
    candidates.push([taskTitle, `${taskTitle} — revised`]);
  }
  for (const [find, replace] of [
    ['Comparison', 'Comparative review'],
    ['Comparative review', 'Comparison'],
    ['Research', 'Deep-research'],
    ['Deep-research', 'Research'],
    ['Cross-corpus', 'Cross corpus'],
  ]) {
    candidates.push([find, replace]);
  }
  for (const [find, replace] of candidates) {
    if (!find || !content.includes(find)) continue;
    if (content.split(find).length - 1 === 1) return { find, replace };
  }
  const h1 = content.match(/<h1[^>]*>([^<]{4,80})<\/h1>/i)?.[1]?.trim();
  if (h1 && content.split(h1).length - 1 === 1) {
    return { find: h1, replace: `${h1} (updated)` };
  }
  const md = content.match(/^#\s+(.+)$/m)?.[1]?.trim();
  if (md && content.split(md).length - 1 === 1) {
    return { find: md, replace: `${md} (updated)` };
  }
  return null;
}

export function strReplaceExact(content, find, replace) {
  const count = content.split(find).length - 1;
  if (count !== 1) return { ok: false, content, reason: `find count ${count}` };
  return { ok: true, content: content.replace(find, replace) };
}

export function resolveStrReplaceSource(generateSource, spec, modelStrRaw, formatId) {
  let strSource = normalizeModelSource(modelStrRaw || '', formatId);
  if (spec && generateSource) {
    const applied = strReplaceExact(generateSource, spec.find, spec.replace);
    if (applied.ok) strSource = applied.content;
    else if (!strSource) strSource = '';
  }
  return strSource;
}

export async function evaluatePhase(formatId, source, requiredIds, renderDir) {
  const empty = { validation: { ok: false, errors: ['empty model output'], warnings: [], citeIds: [] }, renderOk: false, renderError: 'empty', cites: [], citeOk: false };
  const normalized = normalizeModelSource(source, formatId);
  if (!normalized || !substantiveSource(normalized, formatId)) {
    return empty;
  }
  fs.mkdirSync(renderDir, { recursive: true });
  const fmt = FORMATS[formatId];
  const validation = fmt.validate(normalized, { allowedCiteIds: requiredIds });
  const errors = [...validation.errors];
  if (!validation.ok && errors.length === 0) errors.push('validation failed');
  const validationWithSubstance = {
    ...validation,
    ok: validation.ok && substantiveSource(normalized, formatId),
    errors: validation.ok ? validation.errors : errors,
  };

  const rendered = validationWithSubstance.ok
    ? await renderCanvas(formatId, normalized, renderDir)
    : { html: '', error: 'skipped' };
  const renderOk =
    validationWithSubstance.ok && Boolean(rendered.html) && !rendered.error && substantiveSource(normalized, formatId);
  if (rendered.html) {
    fs.writeFileSync(path.join(renderDir, 'page.html'), rendered.html);
  }
  const cites = validationWithSubstance.citeIds?.length
    ? validationWithSubstance.citeIds
    : extractCitationIds(normalized);
  const citeOk = scoreCitationCoverage(requiredIds, cites);
  return {
    validation: validationWithSubstance,
    renderOk,
    renderError: rendered.error,
    renderedHtml: rendered.html,
    cites,
    citeOk,
    source: normalized,
  };
}

export async function rescoreCellArtifacts(workDirRel, task, formatId) {
  const workDir = path.join(SPIKE_ROOT, workDirRel);
  const read = (name) => {
    const p = path.join(workDir, name);
    return fs.existsSync(p) ? fs.readFileSync(p, 'utf8') : '';
  };
  const requiredIds = task.required_cite_ids;
  const genEval = await evaluatePhase(formatId, read('generate.txt'), requiredIds, path.join(workDir, 'render-gen'));
  const spec = genEval.source ? strReplaceSpec(genEval.source, task.title) : null;
  const strSource = resolveStrReplaceSource(genEval.source || '', spec, read('str_replace.txt'), formatId);
  const strEval = strSource
    ? await evaluatePhase(formatId, strSource, requiredIds, path.join(workDir, 'render-str'))
    : null;
  const rwSource = normalizeModelSource(read('rewrite.txt'), formatId);
  const rwEval = await evaluatePhase(formatId, rwSource, requiredIds, path.join(workDir, 'render-rw'));

  let exactReplaceOk = false;
  if (spec && genEval.source) {
    exactReplaceOk = strReplaceExact(genEval.source, spec.find, spec.replace).ok;
  }

  return { genEval, strEval, rwEval, spec, exactReplaceOk };
}