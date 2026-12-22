import assert from 'node:assert/strict';
import test from 'node:test';

import {
  CANVAS_CITE_MESSAGE_TYPE,
  CANVAS_FOLLOWUP_MESSAGE_TYPE,
  CANVAS_OPEN_URL_MESSAGE_TYPE,
  CANVAS_PRINT_HTML_MESSAGE_TYPE,
  CANVAS_FIGURE_REQUEST_MESSAGE_TYPE,
  CANVAS_OPEN_DOCUMENT_MESSAGE_TYPE,
  CANVAS_ERROR_MESSAGE_TYPE,
  CANVAS_PRINT_REQUEST_MESSAGE_TYPE,
  CANVAS_THEME_MESSAGE_TYPE,
  postCanvasFigureResponseToFrame,
  CANVAS_STORAGE_SHIM_SCRIPT,
  handleCanvasIframeMessage,
  openExternalCanvasUrl,
  postCanvasThemeToFrame,
} from '../src/lib/canvas-iframe-bridge.ts';

test('handleCanvasIframeMessage routes cite and url messages from the frame', () => {
  const frame = {};
  let cite;
  let url;
  handleCanvasIframeMessage(
    { source: frame, data: { type: CANVAS_CITE_MESSAGE_TYPE, citeId: 'src_doc_a' } },
    frame,
    {
      onCiteClick: (id) => { cite = id; },
      onOpenUrl: (href) => { url = href; },
    },
  );
  assert.equal(cite, 'src_doc_a');
  handleCanvasIframeMessage(
    { source: frame, data: { type: CANVAS_OPEN_URL_MESSAGE_TYPE, url: 'https://example.com' } },
    frame,
    {
      onOpenUrl: (href) => { url = href; },
    },
  );
  assert.equal(url, 'https://example.com');
});

test('openExternalCanvasUrl rejects non-http protocols', () => {
  assert.equal(openExternalCanvasUrl('javascript:alert(1)'), false);
  assert.equal(openExternalCanvasUrl('ftp://example.com'), false);
});

test('handleCanvasIframeMessage routes follow-up and print html payloads', () => {
  const frame = {};
  let followUp;
  let printPayload;
  handleCanvasIframeMessage(
    { source: frame, data: { type: CANVAS_FOLLOWUP_MESSAGE_TYPE, sectionTitle: 'Results', excerpt: 'Alpha' } },
    frame,
    {
      onFollowUp: (payload) => { followUp = payload; },
    },
  );
  assert.deepEqual(followUp, { canvasId: '', sectionTitle: 'Results', excerpt: 'Alpha' });
  handleCanvasIframeMessage(
    {
      source: frame,
      data: { type: CANVAS_FOLLOWUP_MESSAGE_TYPE, canvasId: 'canvas-9', sectionTitle: 'Results', excerpt: 'Alpha' },
    },
    frame,
    {
      onFollowUp: (payload) => { followUp = payload; },
    },
  );
  assert.deepEqual(followUp, { canvasId: 'canvas-9', sectionTitle: 'Results', excerpt: 'Alpha' });
  handleCanvasIframeMessage(
    { source: frame, data: { type: CANVAS_PRINT_HTML_MESSAGE_TYPE, title: 'Canvas', html: '<p>Hi</p>' } },
    frame,
    {
      onPrintHtml: (payload) => { printPayload = payload; },
    },
  );
  assert.deepEqual(printPayload, { title: 'Canvas', html: '<p>Hi</p>' });
});

test('postCanvasThemeToFrame posts the theme message', () => {
  const messages = [];
  postCanvasThemeToFrame({
    postMessage(payload) { messages.push(payload); },
  }, 'dark');
  assert.deepEqual(messages[0], { type: CANVAS_THEME_MESSAGE_TYPE, mode: 'dark' });
});

test('canvas storage shim script probes localStorage safely', () => {
  assert.match(CANVAS_STORAGE_SHIM_SCRIPT, /localStorage/);
});

test('handleCanvasIframeMessage routes figure and document open requests', () => {
  const frame = { postMessage: () => {} };
  let figureRequest;
  let documentPayload;
  handleCanvasIframeMessage(
    {
      source: frame,
      data: {
        type: CANVAS_FIGURE_REQUEST_MESSAGE_TYPE,
        requestId: 'req-1',
        documentId: 'file-a',
        assetId: 'asset-1',
        page: 2,
      },
    },
    frame,
    {
      onFigureRequest: (payload) => { figureRequest = payload; },
    },
  );
  assert.equal(figureRequest.requestId, 'req-1');
  handleCanvasIframeMessage(
    {
      source: frame,
      data: { type: CANVAS_OPEN_DOCUMENT_MESSAGE_TYPE, documentId: 'file-a', page: 3 },
    },
    frame,
    {
      onOpenDocument: (payload) => { documentPayload = payload; },
    },
  );
  assert.deepEqual(documentPayload, { documentId: 'file-a', page: 3 });
  const posted = [];
  postCanvasFigureResponseToFrame(
  { postMessage: (payload) => posted.push(payload) },
    { requestId: 'req-1', dataUrl: 'data:image/png;base64,AA==' },
  );
  assert.equal(posted[0].type, 'askpdf-canvas-figure-response');
});

test('handleCanvasIframeMessage surfaces canvas boot errors from the frame', () => {
  const frame = {};
  let errorMessage;
  const handled = handleCanvasIframeMessage(
    { source: frame, data: { type: CANVAS_ERROR_MESSAGE_TYPE, message: 'MDXContent is not defined' } },
    frame,
    {
      onCanvasError: (message) => { errorMessage = message; },
    },
  );
  assert.equal(handled, true);
  assert.equal(errorMessage, 'MDXContent is not defined');
  assert.equal(CANVAS_PRINT_REQUEST_MESSAGE_TYPE, 'askpdf-canvas-request-print-html');
});