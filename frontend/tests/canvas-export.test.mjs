import assert from 'node:assert/strict';
import test from 'node:test';
import { JSDOM } from 'jsdom';

import {
  buildCanvasMarkdownExport,
  buildPrintSrcdoc,
  CANVAS_PRINT_FRAME_ID,
  openCanvasPrintDocument,
  PRINT_CONTENT_SECURITY_POLICY,
  sanitizeCanvasExportFilename,
  sanitizePrintableHtml,
} from '../src/lib/canvas-export.ts';

test('sanitizeCanvasExportFilename strips unsafe characters', () => {
  assert.equal(sanitizeCanvasExportFilename('Findings / Q4', '.md'), 'Findings Q4.md');
});

test('buildCanvasMarkdownExport prefixes title when source has no heading', () => {
  const md = buildCanvasMarkdownExport({
    schema_version: 2,
    format: 'mdx',
    title: 'Quarterly review',
    source: 'Body text here.',
    compiled_script: '',
  });
  assert.match(md, /^# Quarterly review/);
  assert.match(md, /Body text here/);
});

test('sanitizePrintableHtml removes scripts, handlers, javascript urls, and follow-up buttons', () => {
  const dom = new JSDOM('<!DOCTYPE html><html><body></body></html>');
  const { document } = dom.window;
  const dirty = [
    '<p onclick="alert(1)">Hi</p>',
    '<script>alert(1)</script>',
    '<a href="javascript:alert(1)">x</a>',
    '<h2>Key Findings<button class="askpdf-section-followup">Ask follow-up</button></h2>',
  ].join('');
  const clean = sanitizePrintableHtml(dirty, document);
  assert.doesNotMatch(clean, /<script/i);
  assert.doesNotMatch(clean, /onclick/i);
  assert.doesNotMatch(clean, /javascript:/i);
  assert.doesNotMatch(clean, /askpdf-section-followup/);
  assert.match(clean, /Key Findings/);
});

test('buildPrintSrcdoc sets strict CSP and print styles', () => {
  const srcdoc = buildPrintSrcdoc('Q4 Review', '<p>Body</p>');
  assert.match(srcdoc, /Content-Security-Policy/);
  assert.match(srcdoc, /script-src 'none'/);
  assert.ok(srcdoc.includes(PRINT_CONTENT_SECURITY_POLICY));
  assert.match(srcdoc, /askpdf-section-followup/);
  assert.match(srcdoc, /<p>Body<\/p>/);
});

test('openCanvasPrintDocument uses hidden sandboxed iframe, not window.open', async () => {
  const dom = new JSDOM('<!DOCTYPE html><html><body></body></html>');
  const { window } = dom.window;
  const previousWindow = globalThis.window;
  const previousDocument = globalThis.document;
  globalThis.window = window;
  globalThis.document = window.document;

  let popupOpened = false;
  window.open = () => {
    popupOpened = true;
    return null;
  };

  let printed = false;
  const originalCreateElement = window.document.createElement.bind(window.document);
  window.document.createElement = (tagName, options) => {
    const element = originalCreateElement(tagName, options);
    if (String(tagName).toLowerCase() !== 'iframe') {
      return element;
    }
    const printWindow = {
      print() {
        printed = true;
      },
      addEventListener() {},
      removeEventListener() {},
    };
    Object.defineProperty(element, 'contentWindow', {
      configurable: true,
      get: () => printWindow,
    });
    queueMicrotask(() => element.dispatchEvent(new window.Event('load')));
    return element;
  };

  openCanvasPrintDocument('Title', '<p>Print me</p><script>x</script>');
  await new Promise((resolve) => queueMicrotask(resolve));
  assert.equal(popupOpened, false);

  const frame = window.document.getElementById(CANVAS_PRINT_FRAME_ID);
  assert.ok(frame);
  assert.equal(frame.getAttribute('sandbox'), 'allow-modals allow-same-origin');
  const srcdoc = frame.getAttribute('srcdoc') || '';
  assert.match(srcdoc, /script-src 'none'/);
  assert.doesNotMatch(srcdoc, /<script>x<\/script>/);
  assert.ok(printed);

  if (previousWindow === undefined) {
    delete globalThis.window;
  } else {
    globalThis.window = previousWindow;
  }
  if (previousDocument === undefined) {
    delete globalThis.document;
  } else {
    globalThis.document = previousDocument;
  }
});