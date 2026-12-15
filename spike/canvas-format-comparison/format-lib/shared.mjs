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

export function loadOpenRouterKey() {
  if (process.env.OPENROUTER_API_KEY) {
    return { key: process.env.OPENROUTER_API_KEY, source: 'OPENROUTER_API_KEY' };
  }
  const envPath = path.join(REPO_ROOT, '.env');
  if (fs.existsSync(envPath)) {
    const body = fs.readFileSync(envPath, 'utf8');
    for (const line of body.split('\n')) {
      const t = line.trim();
      if (t.startsWith('OPENROUTER_API_KEY=')) {
        const key = t.slice('OPENROUTER_API_KEY='.length).trim();
        if (key) return { key, source: '.env OPENROUTER_API_KEY' };
      }
      if (t.startsWith('OPENAI_API_KEY=')) {
        const key = t.slice('OPENAI_API_KEY='.length).trim();
        if (key) return { key, source: '.env OPENAI_API_KEY (proxy)' };
      }
    }
  }
  if (process.env.OPENAI_API_KEY?.trim()) {
    return { key: process.env.OPENAI_API_KEY.trim(), source: 'OPENAI_API_KEY' };
  }
  return null;
}

export function hasOpenRouterKey() {
  const k = loadOpenRouterKey();
  return Boolean(k?.key?.length);
}