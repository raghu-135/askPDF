# Playwright summary (committed snapshot)

Last run on the spike VM: **12/12 tests passed** across Chromium, Firefox, WebKit.

| # | Project | Test | Result |
| --- | --- | --- | --- |
| 1 | chromium | iframe srcdoc + sandbox allow-scripts | pass |
| 2 | chromium | iframe cross-origin canvas port | pass |
| 3 | chromium | shadow DOM in-page (no iframe) | pass |
| 4 | chromium | no sandbox escape console warnings on parent load | pass |
| 5 | firefox | iframe srcdoc + sandbox allow-scripts | pass |
| 6 | firefox | iframe cross-origin canvas port | pass |
| 7 | firefox | shadow DOM in-page (no iframe) | pass |
| 8 | firefox | no sandbox escape console warnings on parent load | pass |
| 9 | webkit | iframe srcdoc + sandbox allow-scripts | pass |
| 10 | webkit | iframe cross-origin canvas port | pass |
| 11 | webkit | shadow DOM in-page (no iframe) | pass |
| 12 | webkit | no sandbox escape console warnings on parent load | pass |

Reproduce: `npm install && npm run build && npm test` in this directory.

Console JSON files (`console-*.json`) are gitignored; see `docs/research/canvas-rendering-sandbox.md` for interpreted console themes.