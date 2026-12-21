import assert from 'node:assert/strict';
import test from 'node:test';

process.env.NEXT_PUBLIC_API_URL = 'http://test-api.example';

const {
  fetchThreadFigureDataUrl,
  resetFigureRenderCacheForTests,
} = await import('../src/lib/canvas-figure-bridge.ts');

test('figure cache hits preserve resolved page and render dimensions', async () => {
  resetFigureRenderCacheForTests();
  const png = Uint8Array.from([137, 80, 78, 71]);
  let fetches = 0;
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async () => {
    fetches += 1;
    return {
      ok: true,
      blob: async () => new Blob([png], { type: 'image/png' }),
      headers: {
        get(name) {
          if (name === 'X-AskPDF-Render-Width') return '320';
          if (name === 'X-AskPDF-Render-Height') return '180';
          if (name === 'X-AskPDF-Render-Page') return '4';
          return null;
        },
      },
    };
  };
  try {
    const payload = {
      requestId: 'fig-1',
      documentId: 'a'.repeat(32),
      assetId: 'pic-1',
    };
    const first = await fetchThreadFigureDataUrl('thread-1', payload);
    const second = await fetchThreadFigureDataUrl('thread-1', payload);
    assert.equal(fetches, 1);
    assert.equal(first.page, 4);
    assert.equal(second.page, 4);
    assert.equal(second.width, 320);
    assert.equal(second.height, 180);
    assert.equal(second.dataUrl, first.dataUrl);
  } finally {
    globalThis.fetch = originalFetch;
    resetFigureRenderCacheForTests();
  }
});
