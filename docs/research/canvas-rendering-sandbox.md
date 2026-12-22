# Deep Research canvas rendering sandbox (spike)

**Status:** design research (Dec 2025); **production** v2 rendering follows this model in
`ResearchCanvasWorkspace` / `CanvasSandboxFrame`. The throwaway harness remains under
`spike/canvas-rendering-sandbox/` for cross-browser regression checks.

## Executive recommendation

**Use a sandboxed iframe with `sandbox="allow-scripts"` (no `allow-same-origin`), a fixed
canvas origin, strict CSP inside the frame, and a typed `postMessage` bridge for `<Cite
id="src_…"/>` → PDF navigation.** This matches how Claude Artifacts, Cursor shared
canvases, ChatGPT MCP Apps, and CodeSandbox/Sandpack isolate model-generated UI, and our
Playwright spike passed in Chromium, Firefox, and WebKit without frame-blocking or
Safe-Browsing-style warnings.

**Do not** render compiled TSX in the main Next.js tree (Shadow DOM + error boundary
only). The spike showed same-origin canvas code can still **navigate the whole app**
(`window.top.location`) and shares cookies/storage with the parent unless you add more
hooks. Shadow DOM does not provide a JavaScript security boundary.

**Separate concern:** `BrowserWorkspaceFrame` (`frontend/src/components/workbench/BrowserWorkspaceFrame.tsx`) embeds the Selkies stream at `http://<host>:8090` with **no `sandbox` attribute** and `allow="camera; microphone; clipboard-read; clipboard-write"`. That pattern is appropriate for a trusted local streaming endpoint, but it is **not** a model-sandbox. Powerful permission prompts and cross-port embedding are a plausible cause of “malicious iframe” heuristics from extensions or enterprise policies—not an inherent ban on sandboxed research canvases.

---

## 1. How similar products render untrusted model UI

| Product | Isolation model | Transport | Notes |
| --- | --- | --- | --- |
| **Claude Artifacts** | Dedicated origin (`*.claudeusercontent.com`), iframe + postMessage | Parent sends artifact payload via `window.postMessage`; viewer is a hosted Next/React app (React Runner for dynamic components) | Anthropic: iframe sandboxes with **site/process isolation** + strict CSP limiting network ([Pragmatic Engineer interview](https://newsletter.pragmaticengineer.com/p/how-anthropic-built-artifacts), [Simon Willison summary](https://simonwillison.net/2024/Aug/28/how-anthropic-built-artifacts/)). Reverse-engineering: [Reid Barber](https://www.reidbarber.com/blog/reverse-engineering-claude-artifacts). Session artifacts: CSP allowlists for CDNs, `*.claudeusercontent.com` sandbox viewer ([Claude Code artifacts docs](https://code.claude.com/docs/en/artifacts)). |
| **Cursor canvases** | Sandboxed iframe route `/api/canvas-frame/` | Sucrase transpile (Worker, 5s cap); imports only from `cursor/canvas` ([AgentDocs canvas compatibility](https://agentdocs.page/docs/canvas)) | Shared viewer: `sandbox="allow-scripts allow-popups allow-popups-to-escape-sandbox"` **without** `allow-same-origin` ([forum report](https://forum.cursor.com/t/shared-canvases-do-not-scroll-in-the-browser/173424)). Community shims alias `cursor/canvas` at build time ([cursor-canvas-web](https://github.com/thisismydesign/cursor-canvas-web)). |
| **ChatGPT “canvas” (editor)** | Side panel editor for writing/code—not arbitrary HTML execution | N/A | Product “canvas” is collaborative editing ([OpenAI announcement](https://openai.com/index/introducing-canvas/)), not the MCP widget sandbox. |
| **ChatGPT MCP Apps / plugins UI** | Sandboxed iframe; per-server origin `https://mcp-endpoint-<hash>.web-sandbox.oaiusercontent.com` | HTML `ui://` resources; JSON-RPC over postMessage; CSP `connectDomains` / `resourceDomains` in metadata ([OpenAI ChatGPT UI docs](https://developers.openai.com/plugins/build/chatgpt-ui.md), [MCP Apps overview](https://aibuku.com/blog/mcp-apps)) | Spec adds optional **sandbox proxy** (nested iframes). Default CSP blocks outbound `connect-src`. |
| **CodeSandbox / Sandpack** | Bundler on **different subdomain** than parent | `sandbox` on iframe + `postMessage` protocol ([Sandpack hosting guide](https://sandpack.codesandbox.io/docs/guides/hosting-the-bundler), [runtime client](https://github.com/codesandbox/sandpack/blob/main/sandpack-client/src/clients/runtime/index.ts)) | Uses `allow-scripts` **and** `allow-same-origin` because the bundler needs normal origin behavior—**stronger threat model** than askPDF needs if we ship a pre-bundled runtime. Enterprise: `frame-ancestors` for embed allowlists ([private packages](https://sandpack.codesandbox.io/docs/getting-started/private-packages)). |

**Common pattern:** untrusted UI runs in a **separate origin** or **opaque sandboxed document**, fixed libraries, CSP blocks network by default, parent communicated via **postMessage** with origin checks.

---

## 2. Why browsers block or warn on iframes (and askPDF localhost)

| Cause | What happens | Applies to askPDF `@ localhost:3000`? | Mitigation for canvases |
| --- | --- | --- | --- |
| **Safe Browsing / phishing heuristics** | Full-page warning if Google/Reputation flags URL or embedded content | **Low** for `http://127.0.0.1:3000` in local Docker; **not verified** on real Safe Browsing lists | Canvases never load remote URLs in the iframe; use srcdoc or trusted local canvas origin only. |
| **X-Frame-Options / CSP `frame-ancestors`** | Child refuses to embed in parent | **Yes** if canvas origin sets `frame-ancestors` too tight or parent omits `frame-src` | Parent CSP: `frame-src` includes canvas origin; canvas HTTP header: `frame-ancestors http://127.0.0.1:3000 http://localhost:3000`. **Do not** rely on `<meta frame-ancestors>` (ignored in Firefox; spike warning). |
| **Sandbox flag mistakes** | `allow-scripts` + `allow-same-origin` lets sandboxed JS read parent cookies (same effective origin) | **Yes** if misconfigured | **Only** `allow-scripts` for research canvas; never `allow-same-origin` unless intentionally collapsing isolation. |
| **Mixed content** | HTTPS parent blocks HTTP iframe | **Yes** when deploying HTTPS | Local dev is all HTTP; production terminate TLS and serve canvas origin HTTPS or use srcdoc/blob on same origin. |
| **Third-party cookies / storage partitioning** | Login/session breakage in embedded sites | **Minor** for offline bundles | Canvas bundle should be stateless; thread state stays in parent. |
| **`blob:` / `data:` / `srcdoc` restrictions** | Enterprise policy blocks opaque URLs | **Possible** in locked-down browsers | Prefer dedicated localhost port (e.g. `127.0.0.1:3001`) with static bundle; keep srcdoc as fallback. |
| **Popup / download / top navigation** | Sandboxed frame blocked from navigating top | **Desired** for model code | Omit `allow-top-navigation*`; spike confirms blocked in all three engines. |
| **Permission policy (`allow="camera…"`)** | Browser/extension treats embed as high risk | **Yes for browser workbench iframe**, not canvas | Do **not** copy `BrowserWorkspaceFrame`’s `allow=` list for canvases. |
| **Extension / AV heuristics** | “Blocked malicious iframe” with little detail | **Possible** on cross-port + powerful permissions | Sandboxed canvas + no privileged `allow` + same machine loopback. |
| **localhost vs LAN** | Hard-coded `localhost` breaks Docker/LAN access | **Yes** — commit `aedc1840` fixed Selkies iframe to `window.location.hostname` | Parameterize canvas origin from `NEXT_PUBLIC_*` or reverse proxy path (`/canvas-frame`). |

---

## 3. Spike prototype (what we built)

Under `spike/canvas-rendering-sandbox/`:

1. **TSX sample** (`sample-canvas.tsx`) using a minimal `askpdf-canvas-kit` with `<Cite id="src_…"/>`.
2. **Iframe (leading design):**
   - **srcdoc** variant: parent fetches HTML shell, sets `iframe.srcdoc`, `sandbox="allow-scripts"`.
   - **Cross-origin** variant: parent `:19100`, canvas bundle `:19101`, same sandbox flags.
   - Inner **meta CSP**: `connect-src 'none'`, inline scripts only.
3. **Non-iframe comparison:** Shadow DOM + React error boundary in the parent page (same bundles, no sandbox).
4. **Playwright** (`npm test`): citation click → parent log, fetch/top-nav probes, intentional crash, console capture per browser.

Regenerate bundles: `npm run build` in the spike folder.

---

## 4. Playwright evidence (Linux CI-style VM, Playwright 1.51)

**Run:** `cd spike/canvas-rendering-sandbox && npm test` — **12/12 passed** (Chromium, Firefox, WebKit).

| Scenario | Chromium | Firefox | WebKit |
| --- | --- | --- | --- |
| srcdoc iframe: render + cite postMessage | Pass | Pass | Pass |
| Cross-origin iframe: render + cite | Pass | Pass | Pass |
| Fetch `https://example.com/` blocked | CSP console error | CSP console error | CSP console error |
| `window.top` navigation blocked | “sandboxed… allow-top-navigation… not set” | “Blocked attempt to navigate another window from a sandboxed frame” | Same as Chromium |
| Thrown error contained; parent healthy | `pageerror` in frame; parent OK | Same | Same (`error:Script error` in log for opaque srcdoc—use error boundary + postMessage) |
| Shadow DOM: top navigation **not** blocked | Navigated to example.com | Same | Same |
| Parent load: no XFO / frame-ancestors **embed** failure | Pass | Pass (ignore sandbox navigation noise) | Pass |

Full console captures: `spike/canvas-rendering-sandbox/test-results/console-{chromium,firefox,webkit}.json` after a test run (gitignored).

**Not verified on this spike:** physical Safari on macOS, Chrome Safe Browsing reputation, enterprise extension suites, or embedding inside a HTTPS production hostname.

---

## 5. Risks and mitigations (phase 1 → production)

| Risk | Mitigation |
| --- | --- |
| Model emits raw `<script src=…>` or import escape | Backend allowlist + AST/import scan; serve only precompiled bundle bytes into the frame. |
| `postMessage` spoofing | Parent accepts messages only from `frame.contentWindow` + expected canvas origin; validate `cite` ids against thread attachments. |
| iframe breakout via `allow-same-origin` | Code review + lint on iframe JSX; deny flag in tests. |
| UX: iframe height / scroll | Follow Cursor resize postMessage pattern (see forum bug); avoid `overflow:hidden` without height contract. |
| Confusion with browser workbench iframe | Distinct route, title, and no `allow="camera…"` on research canvas embeds. |
| WebKit opaque srcdoc error strings | React error boundary inside frame + `postMessage` error payload (implemented in spike bundle). |

---

## 6. Production mapping (Milestone 1)

1. **Backend:** MDX/TSX validation, esbuild compile to `compiled_script`, cite allowlists — see `rag_service` canvas v2 pipeline tests.
2. **Frontend:** sandboxed iframe renderer (`sandbox="allow-scripts"` without `allow-same-origin`); typed `postMessage` for cites and follow-ups.
3. **CSP:** inner frame `connect-src 'none'`; prebundled React + kit (no CDN).
4. **Failure UI:** per-section boundaries in-frame; parent shows a contained card on total failure; legacy v1 store payloads surface `unsupported_canvas` (no v1 renderer).
5. **Tests:** `frontend/tests/canvas-iframe-bridge.test.mjs`, `rag_service/tests/test_canvas_v2_iframe_bundle_pytest.py`, and optional spike Playwright reruns.
6. **Docs:** [research-canvases.md](../research-canvases.md) documents v2-only persistence and API behavior.

---

## References

- [How Anthropic built Artifacts](https://newsletter.pragmaticengineer.com/p/how-anthropic-built-artifacts)
- [Reverse engineering Claude Artifacts](https://www.reidbarber.com/blog/reverse-engineering-claude-artifacts)
- [Claude Code shared artifacts / CSP](https://code.claude.com/docs/en/artifacts)
- [Cursor canvas compatibility (AgentDocs)](https://agentdocs.page/docs/canvas)
- [Cursor shared canvas iframe sandbox (forum)](https://forum.cursor.com/t/shared-canvases-do-not-scroll-in-the-browser/173424)
- [OpenAI ChatGPT UI / MCP widget origins](https://developers.openai.com/plugins/build/chatgpt-ui.md)
- [MCP Apps sandbox proxy and CSP defaults](https://aibuku.com/blog/mcp-apps)
- [Sandpack security / separate subdomain](https://sandpack.codesandbox.io/docs/guides/hosting-the-bundler)
- [MDN: iframe sandbox](https://developer.mozilla.org/en-US/docs/Web/HTML/Element/iframe#sandbox) (flag semantics)
- askPDF: `docs/research-canvases.md`, `frontend/src/components/workbench/BrowserWorkspaceFrame.tsx`