#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { FORMATS } from './format-lib/validators.mjs';
import { renderCanvas } from './format-lib/render.mjs';
import { SPIKE_ROOT } from './format-lib/shared.mjs';

const goldenDir = path.join(SPIKE_ROOT, 'fixtures/golden');
const allowed = ['src_plos_bio_p1', 'src_plos_med_p1'];

async function main() {
  const files = fs.readdirSync(goldenDir).filter((f) => f.endsWith('.txt'));
  let failed = 0;
  for (const file of files) {
    const format = file.split('.')[0];
    const source = fs.readFileSync(path.join(goldenDir, file), 'utf8');
    const v = FORMATS[format].validate(source, { allowedCiteIds: allowed });
    const r = await renderCanvas(format, source, path.join(SPIKE_ROOT, 'dist', format));
  if (!v.ok || !r.html) {
      console.error('FAIL', file, v.errors, r.error);
      failed++;
    } else {
      console.log('OK', file);
    }
  }
  process.exit(failed ? 1 : 0);
}

main();