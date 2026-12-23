import assert from 'node:assert/strict';
import test from 'node:test';

import {
  buildDecisionLeadLine,
  budgetUsageFromInterrupt,
  countReviewIssues,
  formatBudgetDimensionChip,
  formatBudgetMeterLine,
  effectiveObjectiveRequestsLiveWeb,
  guidanceWaivesWebBenchmarks,
  humanizeReviewFindingCode,
  objectiveRequestsLiveWeb,
  reviewLimitationItems,
  normalizeReviewGapText,
  resultReviewContinueLabel,
  resultReviewCanvasBlocksAcceptance,
  RESULT_REVIEW_MISSING_CANVAS_ACCEPT_REASON,
  normalizeInterruptNewlines,
  stripUnresolvedWorkSection,
} from '../src/lib/deep-research-decision-ui.ts';

test('budgetUsageFromInterrupt reads tranche usage from pending usage payload', () => {
  const snapshot = budgetUsageFromInterrupt({
    usage: {
      tranche_index: 2,
      tranche_limits: { model_calls: 3, model_tokens: 1000, tool_calls: 10, elapsed_active_ms: 60000 },
      tranche_usage: { model_calls: 3, model_tokens: 200, tool_calls: 1, elapsed_active_ms: 1000 },
      exhausted_dimensions: ['model_calls'],
    },
  }, null);
  assert.equal(snapshot?.trancheIndex, 2);
  assert.deepEqual(snapshot?.exhaustedDimensions, ['model_calls']);
  assert.match(formatBudgetMeterLine(snapshot), /Model calls 3\/3/);
});

test('buildDecisionLeadLine mentions budget exhaustion for result review', () => {
  const line = buildDecisionLeadLine({
    isBudgetReview: false,
    snapshot: {
      trancheIndex: 1,
      trancheUsage: { model_calls: 3 },
      trancheLimits: { model_calls: 3 },
      exhaustedDimensions: ['model_calls'],
    },
    gapCount: 5,
    reviewFindingCount: 3,
    limitationCount: 8,
  });
  assert.match(line, /Research budget for model calls/i);
  assert.match(line, /8 limitations/i);
  assert.match(line, /5 gaps/i);
});

test('formatBudgetDimensionChip formats active runtime as duration', () => {
  assert.match(formatBudgetDimensionChip('elapsed_active_ms', 24885, 7200000), /25s/);
});

test('countReviewIssues totals structured limitation lines', () => {
  const counts = countReviewIssues({
    warnings: [{ code: 'evidence_critic_issues', details: { issues: ['issue-a', 'issue-b'] } }],
    gaps: ['gap-one'],
  });
  assert.equal(counts.warningCount, 1);
  assert.equal(counts.gapCount, 1);
  assert.equal(counts.reviewFindingCount, 2);
  assert.equal(counts.limitationCount, 3);
  assert.equal(counts.total, 3);
});

test('reviewLimitationItems dedupes critic issues that repeat gaps', () => {
  const gap = 'Web benchmarks or live web evidence were requested in the objective, but web search is off for this task.';
  const items = reviewLimitationItems({
    gaps: [gap],
    warnings: [{ code: 'evidence_critic_issues', details: { issues: [gap, 'Unique critic finding'] } }],
  });
  assert.equal(items.length, 2);
  assert.equal(items[0].kind, 'gap');
  assert.equal(items[1].kind, 'finding');
  assert.equal(items[1].text, 'Unique critic finding');
});

test('objectiveRequestsLiveWeb detects benchmark objectives', () => {
  assert.equal(objectiveRequestsLiveWeb('Compare to typical US bakery benchmarks using web sources'), true);
  assert.equal(objectiveRequestsLiveWeb('Summarize the PDF only'), false);
});

test('guidanceWaivesWebBenchmarks suppresses web mismatch banner', () => {
  assert.equal(guidanceWaivesWebBenchmarks('Focus on parts 1-3; skip web benchmarks.'), true);
  assert.equal(
    effectiveObjectiveRequestsLiveWeb(
      'Compare using web sources',
      ['Focus only on parts 1-3 from the PDF; skip web benchmarks.'],
    ),
    false,
  );
});

test('normalizeReviewGapText extracts structured gap messages', () => {
  const text = normalizeReviewGapText({
    code: 'MISSING_SALES_FIGURES',
    message: 'Sales figures were not found in the document.',
  });
  assert.equal(text, 'Sales figures were not found in the document.');
});

test('reviewLimitationItems includes document_visual_prefetch_failed gap text', () => {
  const gap =
    'document_visual_prefetch_failed: Visual inspection failed for abcd (failed): timeout';
  const items = reviewLimitationItems({ gaps: [gap], warnings: [] });
  assert.equal(items.length, 1);
  assert.equal(items[0].kind, 'gap');
  assert.match(items[0].text, /document_visual_prefetch_failed/);
});

test('resultReviewCanvasBlocksAcceptance stays false for visual-only gap', () => {
  const pending = {
    gaps: ['document_visual_prefetch_failed: Visual inspection failed for abcd (failed): timeout'],
    warnings: [{ code: 'document_visual_prefetch_failed' }],
  };
  assert.equal(resultReviewCanvasBlocksAcceptance(pending), false);
});

test('resultReviewCanvasBlocksAcceptance respects published canvas override', () => {
  const pending = {
    gaps: ['research_canvas_unpublished: missing'],
    warnings: [{ code: 'research_canvas_publish_failed' }],
  };
  assert.equal(resultReviewCanvasBlocksAcceptance(pending), true);
  assert.equal(resultReviewCanvasBlocksAcceptance(pending, { hasPublishedCanvas: true }), false);
  assert.match(RESULT_REVIEW_MISSING_CANVAS_ACCEPT_REASON, /research canvas/i);
});

test('resultReviewContinueLabel shortens when no limitations', () => {
  assert.equal(resultReviewContinueLabel(0), 'Continue with guidance');
  assert.match(resultReviewContinueLabel(2), /another tranche/i);
});

test('humanizeReviewFindingCode maps uppercase critic codes to readable text', () => {
  const items = reviewLimitationItems({
    gaps: [],
    warnings: [{ code: 'INSUFFICIENT_EVIDENCE', details: {} }],
  });
  assert.equal(items.length, 1);
  assert.match(items[0].text, /evidence does not support/i);
  assert.equal(humanizeReviewFindingCode('MISSING_CONTENT'), humanizeReviewFindingCode('missing content'));
});

test('reviewLimitationItems drops review findings that repeat gap topics', () => {
  const items = reviewLimitationItems({
    gaps: ['The document index is not ready for this thread.'],
    warnings: [{ code: 'evidence_critic_issues', details: { issues: ['document index not ready', 'Other issue'] } }],
  });
  assert.equal(items.filter((item) => item.kind === 'finding').length, 1);
  assert.equal(items.find((item) => item.kind === 'finding')?.text, 'Other issue');
});

test('normalizeInterruptNewlines converts escaped newlines', () => {
  assert.equal(normalizeInterruptNewlines('line one\\nline two'), 'line one\nline two');
});

test('stripUnresolvedWorkSection removes runtime appendix after escaped newlines', () => {
  const raw = 'Summary only\\n\\n## Unresolved required work\\n- todo-2 failed';
  assert.equal(stripUnresolvedWorkSection(raw), 'Summary only');
});
