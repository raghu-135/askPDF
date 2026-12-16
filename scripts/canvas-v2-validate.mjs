#!/usr/bin/env node
/**
 * stdin: JSON { "format": "mdx"|"tsx", "source": string, "allowedCiteIds": string[] }
 * stdout: validation result JSON
 */
import { validateCanvasSource } from '../canvas-kit/validators.mjs';

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const raw = Buffer.concat(chunks).toString('utf8').trim();
if (!raw) {
  process.stdout.write(JSON.stringify({ ok: false, errors: ['empty input'], warnings: [], citeIds: [] }));
  process.exit(0);
}
let payload;
try {
  payload = JSON.parse(raw);
} catch (e) {
  process.stdout.write(JSON.stringify({ ok: false, errors: [`invalid json: ${e.message}`], warnings: [], citeIds: [] }));
  process.exit(1);
}
const result = validateCanvasSource(payload.format, payload.source || '', payload.allowedCiteIds || []);
process.stdout.write(JSON.stringify(result));