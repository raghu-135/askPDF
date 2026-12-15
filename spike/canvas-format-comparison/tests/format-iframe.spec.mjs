import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { renderCanvas } from '../format-lib/render.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const golden = path.join(__dirname, '../fixtures/golden/html.txt');
const allowed = ['src_plos_bio_p1', 'src_plos_med_p1'];

test('golden HTML canvas loads in sandboxed iframe without console errors', async ({ page }) => {
  const source = fs.readFileSync(golden, 'utf8');
  const { html, error } = await renderCanvas('html', source, path.join(__dirname, '../dist/pw-html'));
  expect(error).toBeUndefined();
  expect(html).toBeTruthy();
  const errors = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.setContent(
    `<!DOCTYPE html><body>
    <iframe id="c" sandbox="allow-scripts" style="width:900px;height:600px;border:1px solid #ccc"></iframe>
  </body>`,
  );
  await page.evaluate((doc) => {
    document.getElementById('c').srcdoc = doc;
  }, html);
  const frame = page.frameLocator('#c');
  await expect(frame.locator('.cite').first()).toBeVisible({ timeout: 10000 });
  expect(errors).toEqual([]);
});