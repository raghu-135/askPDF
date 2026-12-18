#!/usr/bin/env node
/**
 * stdin: JSON { "format": "mdx"|"tsx", "source": string }
 * stdout: { "ok": true, "compiledScript": string } | { "ok": false, "error": string }
 */
import { register } from 'node:module';
import { pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const kitDir = join(dirname(fileURLToPath(import.meta.url)), '..', 'canvas-kit');
register(join(kitDir, 'jsx-loader.mjs'), pathToFileURL(kitDir + '/'));

const { compileCanvasIframeBootScript, assertBootScriptCspSafe } = await import(join(kitDir, 'compile.mjs'));

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const raw = Buffer.concat(chunks).toString('utf8').trim();
if (!raw) {
  process.stdout.write(JSON.stringify({ ok: false, error: 'empty input' }));
  process.exit(1);
}
let payload;
try {
  payload = JSON.parse(raw);
} catch (e) {
  process.stdout.write(JSON.stringify({ ok: false, error: `invalid json: ${e.message}` }));
  process.exit(1);
}
try {
  const compiledScript = await compileCanvasIframeBootScript(payload.format, payload.source || '');
  assertBootScriptCspSafe(compiledScript);
  process.stdout.write(JSON.stringify({ ok: true, compiledScript }));
} catch (e) {
  process.stdout.write(JSON.stringify({ ok: false, error: e.message || String(e) }));
  process.exit(0);
}