#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from '@playwright/test';
import { SPIKE_ROOT } from './format-lib/shared.mjs';

async function walk(dir) {
  const out = [];
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const p = path.join(dir, ent.name);
    if (ent.isDirectory()) out.push(...(await walk(p)));
    else if (ent.name === 'page.html' && dir.includes('render-gen')) out.push(p);
  }
  return out;
}

async function main() {
  const rawDir = path.join(SPIKE_ROOT, 'results/raw');
  if (!fs.existsSync(rawDir)) {
    console.error('No results/raw — run benchmark first');
    process.exit(1);
  }
  const shotDir = path.join(SPIKE_ROOT, 'screenshots');
  fs.mkdirSync(shotDir, { recursive: true });
  const pages = await walk(rawDir);
  const browser = await chromium.launch();
  const pw = await browser.newPage({ viewport: { width: 920, height: 720 } });

  for (const htmlPath of pages) {
    const cellDir = path.dirname(path.dirname(htmlPath));
    const cellKey = path.basename(cellDir);
    const html = fs.readFileSync(htmlPath, 'utf8');
    await pw.setContent(html, { waitUntil: 'load' });
    const out = path.join(shotDir, `${cellKey}.png`);
    await pw.screenshot({ path: out, fullPage: true });
    console.log('shot', cellKey);
  }
  await browser.close();
  console.log(`Saved ${pages.length} PNGs to screenshots/`);
}

main();