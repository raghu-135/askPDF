#!/usr/bin/env node
/** Renders fixture/golden canvases to screenshots/ (no LLM). */
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from '@playwright/test';
import { FORMATS } from './format-lib/validators.mjs';
import { renderCanvas } from './format-lib/render.mjs';
import { SPIKE_ROOT } from './format-lib/shared.mjs';

const goldenDir = path.join(SPIKE_ROOT, 'fixtures/golden');
const shotDir = path.join(SPIKE_ROOT, 'screenshots');
const allowed = ['src_plos_bio_p1', 'src_plos_med_p1'];

async function main() {
  fs.mkdirSync(shotDir, { recursive: true });
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 920, height: 720 } });

  for (const format of Object.keys(FORMATS)) {
    const file = path.join(goldenDir, `${format}.txt`);
    const source = fs.readFileSync(file, 'utf8');
    const v = FORMATS[format].validate(source, { allowedCiteIds: allowed });
    const r = await renderCanvas(format, source, path.join(SPIKE_ROOT, 'dist', `golden-${format}`));
    if (!v.ok || !r.html) {
      console.error('golden render failed', format, v.errors, r.error);
      continue;
    }
    await page.setContent(r.html, { waitUntil: 'load' });
    const out = path.join(shotDir, `golden-${format}.png`);
    await page.screenshot({ path: out, fullPage: true });
    console.log('wrote', out);
  }
  await browser.close();
}

main();