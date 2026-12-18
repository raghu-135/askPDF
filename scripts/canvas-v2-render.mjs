#!/usr/bin/env node
/**
 * stdin: JSON { "format": "mdx"|"tsx", "source": string }
 * stdout: rendered static HTML fragment JSON { "html": string }
 */
import { register } from 'node:module';
import { pathToFileURL } from 'node:url';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const kitDir = join(dirname(fileURLToPath(import.meta.url)), '..', 'canvas-kit');
register(join(kitDir, 'jsx-loader.mjs'), pathToFileURL(kitDir + '/'));

const { renderCanvasMarkup } = await import(join(kitDir, 'render.mjs'));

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
  process.stdout.write(JSON.stringify({ ok: false, error: e.message }));
  process.exit(1);
}
try {
  const html = await renderCanvasMarkup(payload.format, payload.source || '');
  process.stdout.write(JSON.stringify({ ok: true, html }));
} catch (e) {
  process.stdout.write(JSON.stringify({ ok: false, error: e.message }));
  process.exit(1);
}