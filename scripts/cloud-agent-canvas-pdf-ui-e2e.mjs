#!/usr/bin/env node
/**
 * UI-only E2E: ordinary chat canvas + PdfFigure, and Deep Research review → canvas.
 * No direct HTTP API calls for setup — only browser interaction at :3000.
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { createRequire } from 'node:module';
import {
  DEFAULT_ART_DIR,
  DEFAULT_BASE_URL,
  REAL_UI_VIEWPORT,
  REPO_ROOT,
  ScreenshotGuard,
  chatRateLimitPause,
  ensureProjectAndThread,
  openUploadedDocumentTab,
  selectLlmModel,
  typeAndSendChat,
  uploadPdfThroughUi,
  waitForAssistantAnswer,
  waitForComposerReady,
} from './cloud-agent-e2e-lib.mjs';

const FLOW_B_REVIEW_TIMEOUT_MS = 1_200_000;

const requireFromFrontend = createRequire(path.join(REPO_ROOT, 'frontend/package.json'));
const { chromium } = requireFromFrontend('@playwright/test');

const MODEL_PRIMARY = process.env.ASKPDF_E2E_LLM_MODEL || 'nvidia/nemotron-3.5-super-vl:free';
const MODEL_FALLBACK = process.env.ASKPDF_E2E_LLM_MODEL_FALLBACK || 'google/gemini-2.5-flash-lite';
const PDF_PATH =
  process.env.ASKPDF_E2E_PDF
  || path.join(REPO_ROOT, 'benchmarks/fixtures/bundled/plos-biology-0020391.pdf');
const ART_DIR = DEFAULT_ART_DIR;

function gitSha() {
  const r = spawnSync('git', ['rev-parse', 'HEAD'], { cwd: REPO_ROOT, encoding: 'utf8' });
  return r.status === 0 ? r.stdout.trim() : 'unknown';
}

async function selectModelWithFallback(page) {
  try {
    await selectLlmModel(page, MODEL_PRIMARY);
    return MODEL_PRIMARY;
  } catch (error) {
    console.warn('[canvas-pdf-ui-e2e] primary model failed, trying fallback:', error?.message || error);
    await selectLlmModel(page, MODEL_FALLBACK);
    return MODEL_FALLBACK;
  }
}

function canvasFrame(page) {
  return page.locator('iframe[sandbox="allow-scripts"]').last();
}

async function approvePendingChatReviews(page, timeoutMs = 900_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const footer = page.getByTestId('review-decision-footer');
    if (await footer.isVisible({ timeout: 2000 }).catch(() => false)) {
      const approveOnce = page.getByRole('button', { name: /^Approve once$/i }).first();
      const approveRun = page.getByRole('button', { name: /^Approve for this run$/i }).first();
      const approve = page.getByRole('button', { name: /^Approve$/i }).first();
      if (await approveOnce.isVisible({ timeout: 1000 }).catch(() => false)) {
        await approveOnce.click();
      } else if (await approveRun.isVisible({ timeout: 1000 }).catch(() => false)) {
        await approveRun.click();
      } else if (await approve.isVisible({ timeout: 1000 }).catch(() => false)) {
        await approve.click();
      }
      await page.waitForTimeout(4000);
      continue;
    }
    const canvasCard = page.getByTestId('chat-message-list').getByText('Research canvas', { exact: true }).first();
    if (await canvasCard.isVisible({ timeout: 1500 }).catch(() => false)) {
      return;
    }
    const sending = page.getByPlaceholder(/Sending/i);
    if (await sending.isVisible({ timeout: 500 }).catch(() => false)) {
      await page.waitForTimeout(4000);
      continue;
    }
    await page.waitForTimeout(3000);
  }
  throw new Error('Timed out waiting for canvas publish (review / assistant)');
}

async function waitForCanvasTab(page, timeoutMs = 900_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const openFromMessage = page
      .getByTestId('chat-message-list')
      .getByText('Research canvas', { exact: true })
      .first();
    if (await openFromMessage.isVisible({ timeout: 1500 }).catch(() => false)) {
      const openBtn = page.getByRole('button', { name: /^Open$/i }).last();
      if (await openBtn.isVisible({ timeout: 1000 }).catch(() => false)) {
        await openBtn.click();
        await canvasFrame(page).waitFor({ state: 'attached', timeout: 300_000 });
        return;
      }
      await openFromMessage.click();
      await canvasFrame(page).waitFor({ state: 'attached', timeout: 300_000 }).catch(() => {});
      return;
    }
    const canvasTab = page.getByRole('tab', { name: /canvas/i }).first();
    if (await canvasTab.isVisible({ timeout: 1500 }).catch(() => false)) {
      await canvasTab.click();
      return;
    }
    await page.waitForTimeout(4000);
  }
  throw new Error('Timed out waiting for canvas to publish in the UI');
}

async function assertPdfFigureInCanvas(page) {
  const frame = canvasFrame(page);
  await frame.locator('body').waitFor({ state: 'attached', timeout: 120_000 });
  const img = frame.locator('img').first();
  await img.waitFor({ state: 'visible', timeout: 120_000 });
  const metrics = await img.evaluate((el) => ({
    complete: el.complete,
    naturalWidth: el.naturalWidth,
    naturalHeight: el.naturalHeight,
  }));
  if (!metrics.complete || metrics.naturalWidth <= 0 || metrics.naturalHeight <= 0) {
    throw new Error(`PdfFigure image not loaded: ${JSON.stringify(metrics)}`);
  }
  return metrics;
}

async function clickPdfFigureJumpToSource(page) {
  const frame = canvasFrame(page);
  const jump = frame.getByRole('button', { name: /View in PDF|Open in PDF/i }).first();
  if (await jump.isVisible({ timeout: 5000 }).catch(() => false)) {
    await jump.click();
    return;
  }
  await frame.locator('img').first().click();
  const docTab = page.getByRole('tab', { name: /\.pdf/i }).first();
  await docTab.waitFor({ state: 'visible', timeout: 60_000 });
}

async function openDeepResearchPanel(page) {
  const drBtn = page.getByRole('button', { name: /^Deep Research$/i }).first();
  await drBtn.waitFor({ timeout: 60_000 });
  await drBtn.click();
  const newTask = page.getByRole('menuitem', { name: /New Deep Research task/i }).first();
  await newTask.waitFor({ timeout: 30_000 });
  await newTask.click();
  await page.getByPlaceholder(/Describe a new Deep Research objective/i).waitFor({ timeout: 30_000 });
}

async function selectDeepResearchAgentDefinition(page) {
  const combo = page.getByRole('combobox', { name: /Agent definition/i }).first();
  await combo.waitFor({ timeout: 60_000 });
  await combo.click();
  const option = page
    .getByRole('option', { name: /Deep Research/i })
    .first();
  await option.waitFor({ timeout: 30_000 });
  await option.click();
}

async function waitForDeepResearchReviewPanel(page, timeoutMs = 900_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const reviewFooter = page.getByTestId('review-decision-footer');
    if (await reviewFooter.isVisible({ timeout: 2000 }).catch(() => false)) {
      return;
    }
    const awaiting = page.getByText(/Awaiting your decision/i).first();
    if (await awaiting.isVisible({ timeout: 1000 }).catch(() => false)) {
      return;
    }
    const queued = page.getByText(/^Queued$/i).first();
    if (await queued.isVisible({ timeout: 500 }).catch(() => false)) {
      await page.waitForTimeout(5000);
      continue;
    }
    await page.waitForTimeout(4000);
  }
  throw new Error('Deep Research review panel did not appear (task may be stuck queued)');
}

async function run() {
  if (!fs.existsSync(PDF_PATH)) {
    throw new Error(`PDF not found: ${PDF_PATH}`);
  }
  fs.mkdirSync(ART_DIR, { recursive: true });
  const guard = new ScreenshotGuard(ART_DIR);
  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({ viewport: REAL_UI_VIEWPORT });
  const page = await context.newPage();
  const consoleErrors = [];
  page.on('console', (msg) => {
    if (msg.type() === 'error') consoleErrors.push(msg.text());
  });

  const testedSha = gitSha();
  let modelUsed = MODEL_PRIMARY;

  try {
  await page.goto(DEFAULT_BASE_URL, { waitUntil: 'domcontentloaded', timeout: 120_000 });
  await ensureProjectAndThread(page);
  modelUsed = await selectModelWithFallback(page);
  await uploadPdfThroughUi(page, PDF_PATH);
  await waitForComposerReady(page);
  await page.waitForFunction(
    () => {
      const el = document.querySelector('[data-testid="chat-composer-input"]');
      return el instanceof HTMLTextAreaElement && !el.disabled;
    },
    undefined,
    { timeout: 900_000 },
  );
  await guard.capture(page, 'flow-a-01-upload-indexed.png', { requireChatWorkspace: true });

  await chatRateLimitPause();
  const canvasPrompt =
    'Create a visual research canvas that embeds figures from the uploaded PDF using <PdfFigure /> components with captions. Include at least one figure from an inner page and cite the document.';
  await typeAndSendChat(page, canvasPrompt);
  await approvePendingChatReviews(page, 1_200_000);
  await waitForAssistantAnswer(page, { sendingTimeoutMs: 1_200_000 });
  await waitForCanvasTab(page);
  await guard.capture(page, 'flow-a-02-canvas-opened.png', { requireChatWorkspace: true });
  const figureMetrics = await assertPdfFigureInCanvas(page);
  await guard.capture(page, 'flow-a-03-pdffigure-rendered.png', { requireChatWorkspace: true });
  await clickPdfFigureJumpToSource(page);
  await page.waitForTimeout(2000);
  await guard.capture(page, 'flow-a-04-jump-to-pdf-page.png', { requireChatWorkspace: true });

  await openDeepResearchPanel(page);
  const drObjective =
    'Build a research canvas summarizing the main figures in the attached PDF with embedded <PdfFigure /> visuals and short captions.';
  const drComposer = page.getByPlaceholder(/Describe a new Deep Research objective/i);
  await drComposer.fill(drObjective);
  await page.keyboard.press('Enter');
  await waitForDeepResearchReviewPanel(page);
  await guard.capture(page, 'flow-b-01-review-panel.png', { requireChatWorkspace: true });
  const deadline = Date.now() + FLOW_B_REVIEW_TIMEOUT_MS;
  while (Date.now() < deadline) {
    const approve = page.getByRole('button', { name: /^Approve$/i }).first();
    if (await approve.isVisible({ timeout: 2000 }).catch(() => false)) {
      await approve.click();
      await page.waitForTimeout(3000);
    }
    const openFromMessage = page.getByTestId('chat-message-list').getByText('Research canvas').first();
    if (await openFromMessage.isVisible({ timeout: 2000 }).catch(() => false)) break;
    if (await canvasFrame(page).isVisible({ timeout: 1000 }).catch(() => false)) break;
    await page.waitForTimeout(5000);
  }
  await waitForCanvasTab(page, Math.max(60_000, deadline - Date.now()));
  await assertPdfFigureInCanvas(page);
  await guard.capture(page, 'flow-b-02-deep-research-canvas-pdffigure.png', { requireChatWorkspace: true });

  const md5Errors = consoleErrors.filter((line) => /mdx|canvas/i.test(line));
  if (md5Errors.length) {
    throw new Error(`Canvas console errors: ${md5Errors.slice(0, 5).join(' | ')}`);
  }

  const meta = {
    tested_sha: testedSha,
    model: modelUsed,
    pdf: PDF_PATH,
    flow_a_pdffigure: figureMetrics,
    screenshots: guard.paths.map((p) => ({
      path: p,
      md5: crypto.createHash('md5').update(fs.readFileSync(p)).digest('hex'),
    })),
    captured_at: new Date().toISOString(),
  };
  const metaPath = path.join(ART_DIR, 'canvas-pdf-ui-e2e-metadata.json');
  fs.writeFileSync(metaPath, `${JSON.stringify(meta, null, 2)}\n`);
  console.log('[canvas-pdf-ui-e2e] success', metaPath);
  } finally {
    await context.close();
    await browser.close();
  }
}

run().catch((err) => {
  console.error('[canvas-pdf-ui-e2e] failed:', err);
  process.exitCode = 1;
});