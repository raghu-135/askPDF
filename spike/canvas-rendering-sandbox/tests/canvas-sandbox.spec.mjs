import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PARENT = process.env.SPIKE_PARENT_URL || 'http://127.0.0.1:19100';

const consoleLogs = [];

test.beforeEach(async ({ page }) => {
  page.on('console', (msg) => {
    consoleLogs.push({
      browser: test.info().project.name,
      type: msg.type(),
      text: msg.text(),
      url: page.url(),
    });
  });
  page.on('pageerror', (err) => {
    consoleLogs.push({
      browser: test.info().project.name,
      type: 'pageerror',
      text: String(err),
      url: page.url(),
    });
  });
});

test.afterAll(() => {
  const outDir = path.join(__dirname, '..', 'test-results');
  fs.mkdirSync(outDir, { recursive: true });
  const byBrowser = {};
  for (const entry of consoleLogs) {
    byBrowser[entry.browser] ??= [];
    byBrowser[entry.browser].push(entry);
  }
  for (const [browser, entries] of Object.entries(byBrowser)) {
    fs.writeFileSync(
      path.join(outDir, `console-${browser}.json`),
      JSON.stringify(entries, null, 2),
    );
  }
});

async function runScenario(page, pagePath, frameLocator) {
  await page.goto(`${PARENT}${pagePath}`);
  await expect(page.locator('#parent-health')).toContainText('Parent healthy');

  const frame = frameLocator(page);
  await expect(frame.locator('text=Evidence summary')).toBeVisible({ timeout: 15000 });

  const cite = frame.locator('button.cite').first();
  await cite.click();
  await expect(page.locator('#cite-log')).toContainText('src_doc_ab12_p4');

  await frame.locator('#probe-fetch').click();
  await expect(page.locator('#cite-log')).toContainText('probe:fetch:blocked', {
    timeout: 10000,
  });

  await frame.locator('#probe-top-nav').click();
  await expect(page.locator('#cite-log')).toContainText('probe:top-nav:blocked', {
    timeout: 10000,
  });

  await expect(page).toHaveURL(/127\.0\.0\.1/);

  await frame.locator('#throw-error').click();
  await expect(page.locator('#cite-log')).toHaveText(/intentional canvas crash|error:.*crash|error:Script error/, {
    timeout: 10000,
  });
  await expect(page.locator('#parent-health')).toContainText('Parent healthy');
}

test('iframe srcdoc + sandbox allow-scripts', async ({ page }) => {
  await runScenario(page, '/parent-iframe-srcdoc.html', () =>
    page.frameLocator('#canvas-frame'),
  );
});

test('iframe cross-origin canvas port', async ({ page }) => {
  await runScenario(page, '/parent-iframe-cross-origin.html', () =>
    page.frameLocator('#canvas-frame'),
  );
});

test('shadow DOM in-page (no iframe)', async ({ page }) => {
  await page.goto(`${PARENT}/parent-shadow.html`);
  await expect(page.locator('#parent-status')).toContainText('mounted');
  await expect(page.locator('#parent-health')).toContainText('Parent healthy');

  const cite = page.locator('button.cite').first();
  await cite.click();
  await expect(page.locator('#cite-log')).toContainText('src_doc_ab12_p4');

  await page.locator('#throw-error').click();
  await expect(page.locator('#cite-log')).toContainText(/intentional canvas crash|error:/, {
    timeout: 10000,
  });
  await expect(page.locator('#parent-health')).toContainText('Parent healthy');

  await page.locator('#probe-fetch').click();
  await expect(page.locator('#cite-log')).toContainText('probe:fetch:blocked', {
    timeout: 10000,
  });

  // Same-origin in-page render: top navigation is NOT sandboxed (spike documents the gap).
  await page.locator('#probe-top-nav').click();
  await expect(page).toHaveURL(/example\.com/, { timeout: 10000 });
});

test('no sandbox escape console warnings on parent load', async ({ page }) => {
  const browser = test.info().project.name;
  const localLogs = [];
  page.on('console', (msg) => {
    localLogs.push({ type: msg.type(), text: msg.text() });
  });
  page.on('pageerror', (err) => {
    localLogs.push({ type: 'pageerror', text: String(err) });
  });

  await page.goto(`${PARENT}/parent-iframe-srcdoc.html`);
  await expect(page.frameLocator('#canvas-frame').locator('text=Evidence summary')).toBeVisible({
    timeout: 15000,
  });
  await page.waitForTimeout(500);

  const blockedFrame = localLogs.filter(
    (e) =>
      /refused to display|X-Frame-Options|about:blank/i.test(e.text) &&
      !/Blocked attempt to navigate another window from a sandboxed frame/i.test(e.text) &&
      !/Content-Security-Policy|connect-src|example\.com|frame-ancestors/i.test(e.text),
  );
  expect(blockedFrame, `[${browser}] ${JSON.stringify(localLogs, null, 2)}`).toEqual([]);
});