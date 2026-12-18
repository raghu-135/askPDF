import assert from 'node:assert/strict';
import test from 'node:test';

import {
  CANVAS_CITE_MESSAGE_TYPE,
  CANVAS_OPEN_URL_MESSAGE_TYPE,
  handleCanvasIframeMessage,
  openExternalCanvasUrl,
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