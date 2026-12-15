# SPIKE — canvas rendering sandbox (throwaway)

**Not production code.** Research prototype for Deep Research TSX canvases: iframe
vs in-page rendering, `postMessage` cite round-trip, and cross-browser checks.

```bash
cd spike/canvas-rendering-sandbox
npm install
npm run build
npm test
```

`npm test` starts the dual-origin static server, runs Playwright (Chromium,
Firefox, WebKit), and writes `test-results/console-*.json`.

See [docs/research/canvas-rendering-sandbox.md](../../docs/research/canvas-rendering-sandbox.md).