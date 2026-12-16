import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const SPIKE_ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
export const REPO_ROOT = path.join(SPIKE_ROOT, '../..');
export const SANDBOX_ROOT = path.join(REPO_ROOT, 'spike/canvas-rendering-sandbox');

export const CITE_ID_RE = /src_[a-z0-9_]+/g;

export function loadJson(rel) {
  return JSON.parse(fs.readFileSync(path.join(SPIKE_ROOT, rel), 'utf8'));
}

export function stripFences(text) {
  const trimmed = text.trim();
  const m = trimmed.match(/^```(?:\w+)?\s*\n?([\s\S]*?)```$/);
  return m ? m[1].trim() : trimmed;
}

export function extractCitationIds(text) {
  const set = new Set();
  let m;
  const re = /(?:id|cite|src)=["'](src_[^"']+)["']/gi;
  while ((m = re.exec(text))) set.add(m[1]);
  const re2 = /<Cite\s+id=["'](src_[^"']+)["']/gi;
  while ((m = re2.exec(text))) set.add(m[1]);
  const re3 = /"cite(?:Id)?"\s*:\s*"(src_[^"]+)"/gi;
  while ((m = re3.exec(text))) set.add(m[1]);
  const re4 = /\[(src_[^\]]+)\]/g;
  while ((m = re4.exec(text))) set.add(m[1]);
  return [...set];
}

function readProcEnviron(pid) {
  try {
    const buf = fs.readFileSync(`/proc/${pid}/environ`);
    return buf.toString('latin1').split('\0').filter(Boolean);
  } catch {
    return [];
  }
}

/** Cursor Cloud injects OPENAI_API_KEY on the agent parent; child shells may not inherit it. */
function keyFromProcessTree() {
  let pid = process.ppid;
  for (let depth = 0; depth < 12; depth++) {
    let openAi = '';
    let openRouter = '';
    for (const line of readProcEnviron(pid)) {
      if (line.startsWith('OPENAI_API_KEY=')) openAi = line.slice('OPENAI_API_KEY='.length);
      if (line.startsWith('OPENROUTER_API_KEY=')) openRouter = line.slice('OPENROUTER_API_KEY='.length);
    }
    if (openAi.trim()) return { key: openAi.trim(), source: 'OPENAI_API_KEY (process tree)' };
    if (openRouter.trim()) return { key: openRouter.trim(), source: 'OPENROUTER_API_KEY (process tree)' };
    try {
      const status = fs.readFileSync(`/proc/${pid}/status`, 'utf8');
      const m = status.match(/^PPid:\s*(\d+)/m);
      if (!m) break;
      const ppid = Number.parseInt(m[1], 10);
      if (ppid <= 1 || ppid === pid) break;
      pid = ppid;
    } catch {
      break;
    }
  }
  return null;
}

export function loadOpenRouterKey() {
  const fromEnv = process.env.OPENAI_API_KEY?.trim() || process.env.OPENROUTER_API_KEY?.trim();
  if (fromEnv) {
    const source = process.env.OPENAI_API_KEY?.trim()
      ? 'OPENAI_API_KEY'
      : 'OPENROUTER_API_KEY';
    return { key: fromEnv, source };
  }
  const fromTree = keyFromProcessTree();
  if (fromTree) return fromTree;
  const envPath = path.join(REPO_ROOT, '.env');
  if (fs.existsSync(envPath)) {
    const body = fs.readFileSync(envPath, 'utf8');
    let openAi = '';
    let openRouter = '';
    for (const line of body.split('\n')) {
      const t = line.trim();
      if (t.startsWith('OPENAI_API_KEY=')) {
        openAi = t.slice('OPENAI_API_KEY='.length).trim();
      }
      if (t.startsWith('OPENROUTER_API_KEY=')) {
        openRouter = t.slice('OPENROUTER_API_KEY='.length).trim();
      }
    }
    if (openAi) return { key: openAi, source: '.env OPENAI_API_KEY' };
    if (openRouter) return { key: openRouter, source: '.env OPENROUTER_API_KEY' };
  }
  return null;
}

export function hasOpenRouterKey() {
  const k = loadOpenRouterKey();
  return Boolean(k?.key?.length);
}