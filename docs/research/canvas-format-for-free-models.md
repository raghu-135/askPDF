# Deep Research canvas authoring format (free / open models)

**Status:** research spike (Dec 2025). **Production code unchanged.** Harness:
`spike/canvas-format-comparison/` (validators, corpus, OpenRouter runner) on top of
`spike/canvas-rendering-sandbox/` (sandboxed iframe from [PR #140](https://github.com/raghu-135/askPDF/pull/140)).

## Executive recommendation

**Live data (primary tiers):** composite pass rates — mdx 82.1%, md_json 50.4%, html 37.1%, tsx 19.6%. A vs B finalist comparison favors **Format B (single-file HTML + kit)** on composite pass rate (37.1% vs 19.6%). Overall format leader across all primary cells is **MDX (C)** (82.1%); use MDX-shaped prompts or treat **html** as the iframe finalists pair for phase 2. Include **meta/muse-ember-1.1:free** in production evals when OpenRouter rate limits allow (design-leaderboard strength). Format D (Markdown+JSON) remains the repair/fallback path.

---

## 1. Desk research — what other products ask models to write

| Product | Model-facing format | Stack / constraints | Sources |
| --- | --- | --- | --- |
| **Claude Artifacts** | Typed artifact; UI uses `application/vnd.ant.react` | Default-export React component; Tailwind; optional lucide, recharts, shadcn; no required props | [Artifacts system prompt](https://zerotwo.ai/prompts/system-prompts/anthropic/anthropic-claude-artifacts), [Pragmatic Engineer / isolation](https://newsletter.pragmaticengineer.com/p/how-anthropic-built-artifacts) (cited in `canvas-rendering-sandbox.md`) |
| **Cursor canvases** | Single `.canvas.tsx` | Imports **only** `cursor/canvas`; default export; inline data; Sucrase in iframe sandbox | [AgentDocs canvas](https://agentdocs.page/docs/canvas), [Canvas skill notes](https://wiki.kevinliu.studio/wiki/skills/deprecated/canvas) |
| **ChatGPT “canvas”** | Side-panel **editor** for writing/code | Not arbitrary HTML execution in a sandbox widget | [OpenAI canvas announcement](https://openai.com/index/introducing-canvas/) |
| **ChatGPT MCP Apps** | `ui://` HTML resources + CSP | Sandboxed iframe + postMessage | [OpenAI MCP UI docs](https://developers.openai.com/apps-sdk/) (see `canvas-rendering-sandbox.md`) |
| **v0** | MDX with `<CodeProject>` + `tsx file="path"` | React, TypeScript, Tailwind, shadcn preinstalled in preview runtime | [v0 prompt](https://github.com/dontriskit/awesome-ai-system-prompts/blob/main/v0/2025-08-11-prompt.md) |
| **bolt.new** | XML `<boltArtifact>` + `<boltAction type="file">` | Multi-file Vite/React project in WebContainer; not single-file canvas | [bolt.new prompts.ts](https://github.com/stackblitz/bolt.new/blob/main/app/lib/.server/llm/prompts.ts) |

**Open-model front-end evidence (not askPDF-specific):**

| Signal | Finding | Source |
| --- | --- | --- |
| WebDev / Code Arena | Pairwise human preference on **built web apps**; legacy board lists **Qwen3-Coder-480B** and **gpt-oss-120b** among strong scorers; **Qwen3-235B** and **DeepSeek** OSS models rank highly | [Benchmark Almanac](https://www.benchmarkalmanac.com/benchmarks/webdev-arena/), [arena.ai WebDev](https://arena.ai/blog/webdev-arena) |
| Model cards (Nemotron 3.5) | NVIDIA positions Nemotron 3.5 Super as multimodal general/coding agent model; askPDF default free route matches `:free` slug on OpenRouter | [OpenRouter models API](https://openrouter.ai/api/v1/models), snapshot `spike/canvas-format-comparison/openrouter-free-models-snapshot.json` |
| Qwen3-Coder | Coder-family instruct models aimed at agentic coding / UI generation | [Qwen3-Coder blog](https://qwenlm.github.io/blog/qwen3-coder/) (model family; **not** live-tested in this VM) |
| gpt-oss | OpenAI open-weight line (20B / 120B) with Apache license; documented for tool use and coding | [gpt-oss model card](https://openai.com/index/gpt-oss/) (**not** live-tested here) |

---

## 2. Formats compared in this spike

| ID | Format | Validator highlights | Render path |
| --- | --- | --- | --- |
| **A `tsx`** | React TSX + `askpdf-canvas-kit` | Sucrase parse; imports allowlisted; no fetch/URLs; cite ids ∈ provided set | esbuild IIFE → PR #140 frame template |
| **B `html`** | Single-file HTML + inline CSS | Tag allowlist; optional kit script injected at render | `srcdoc` / iframe HTML shell |
| **C `mdx`** | Markdown + `<Cite>` `<Callout>` `<Table>` `<BarChart>` | Component allowlist; no imports | Lightweight MDX-ish → HTML + kit |
| **D `md_json`** | Markdown + ` ```askpdf` JSON blocks | JSON schema per block type; bracket cites | Markdown → HTML + block bootstrap |

Corpus: CC BY / CC BY-SA chunks from `benchmarks/fixtures/bundled/` → `corpus/chunks.json` (`src_*` ids). Tasks: `corpus/tasks.json` (comparison table, chart summary, section breakdown, gaps).

Golden pipeline (no LLM): `fixtures/golden/*.txt` — **4/4 validator pass + iframe render** (`npm run smoke`, `npm run golden-screenshots`).

Example renders (committed PNGs):

| Format | Screenshot |
| --- | --- |
| A TSX | ![golden tsx](../../spike/canvas-format-comparison/screenshots/golden-tsx.png) |
| B HTML | ![golden html](../../spike/canvas-format-comparison/screenshots/golden-html.png) |
| C MDX | ![golden mdx](../../spike/canvas-format-comparison/screenshots/golden-mdx.png) |
| D MD+JSON | ![golden md_json](../../spike/canvas-format-comparison/screenshots/golden-md_json.png) |

Playwright: sandboxed iframe loads golden HTML (`npm run test:pw` in `spike/canvas-format-comparison`).

---

## 3. OpenRouter models confirmed (Dec 2025)

**`:free` slugs on OpenRouter (13 total):** see `openrouter-free-models-snapshot.json`. Strongest tiers used for this study’s **primary** matrix:

| Model | Role |
| --- | --- |
| `nvidia/nemotron-3.5-super-vl:free` | askPDF default free |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | Larger free Nemotron |
| `google/gemma-4-31b-it:free` | Large free general |
| `z-ai/glm-5.3:free` | Strong free general |
| `nvidia/nemotron-3.5-lightning:free` | Fast free Nemotron |
| `meta/muse-ember-1.1:free` | Design-leaderboard free tier (WebDev / Design Arena HTML) |
| `qwen/qwen3-coder-next` | Top open **coder** reference (paid micro-pricing on OR) |
| `openai/gpt-oss-120b` | Open-weight general/coding reference (paid micro-pricing) |

**Not on OpenRouter as `:free` at fetch time:** `qwen/qwen3-coder-*:free`, `openai/gpt-oss-120b:free`, `particle-ai/particle-1:free` (particle exists as paid `particle-ai/particle-1` only).

**Reference only (do not drive format choice):** `particle-ai/particle-1`, `mistralai/mistral-nemo`.

---

## 4. Live OpenRouter benchmark

| Item | Result |
| --- | --- |
| `OPENROUTER_API_KEY` in VM env | not set |
| API key used | `OPENAI_API_KEY` |
| Run status | `complete` |
| OpenRouter requests | **726** |
| Estimated spend | **~$0.2533** |

### 4.1 Live results (primary + open reference tiers)

| Model | Format | Val pass (gen) | Render OK | Cite OK | str_replace | rewrite | Avg gen ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| meta/muse-ember-1.1:free | html | 100% | 100% | 0% | 0% | 100% | 10367 |
| meta/muse-ember-1.1:free | md_json | 0% | 0% | 0% | 0% | 0% | 9889 |
| meta/muse-ember-1.1:free | mdx | 100% | 100% | 0% | 0% | 88% | 9673 |
| meta/muse-ember-1.1:free | tsx | 0% | 0% | 0% | 0% | 0% | 10169 |
| nvidia/nemotron-3-ultra-550b-a55b:free | html | 0% | 0% | 100% | 0% | 0% | 69423 |
| nvidia/nemotron-3-ultra-550b-a55b:free | md_json | 88% | 88% | 88% | 50% | 88% | 32424 |
| nvidia/nemotron-3-ultra-550b-a55b:free | mdx | 100% | 100% | 100% | 100% | 100% | 37285 |
| nvidia/nemotron-3-ultra-550b-a55b:free | tsx | 88% | 25% | 88% | 38% | 50% | 81064 |
| nvidia/nemotron-3.5-lightning:free | html | 100% | 100% | 0% | 13% | 100% | 20796 |
| nvidia/nemotron-3.5-lightning:free | md_json | 0% | 0% | 0% | 0% | 0% | 16970 |
| nvidia/nemotron-3.5-lightning:free | mdx | 100% | 100% | 0% | 0% | 100% | 17263 |
| nvidia/nemotron-3.5-lightning:free | tsx | 0% | 0% | 0% | 0% | 0% | 19872 |
| nvidia/nemotron-3.5-super-vl:free | html | 88% | 88% | 0% | 0% | 50% | 37725 |
| nvidia/nemotron-3.5-super-vl:free | md_json | 50% | 50% | 75% | 25% | 63% | 33230 |
| nvidia/nemotron-3.5-super-vl:free | mdx | 100% | 100% | 75% | 25% | 75% | 37274 |
| nvidia/nemotron-3.5-super-vl:free | tsx | 0% | 0% | 0% | 0% | 0% | 39362 |
| openai/gpt-oss-120b | html | 0% | 0% | 100% | 0% | 0% | 9690 |
| openai/gpt-oss-120b | md_json | 100% | 100% | 88% | 88% | 88% | 3492 |
| openai/gpt-oss-120b | mdx | 100% | 100% | 100% | 100% | 100% | 3428 |
| openai/gpt-oss-120b | tsx | 38% | 25% | 100% | 0% | 75% | 6477 |
| qwen/qwen3-coder-next | html | 0% | 0% | 75% | 0% | 0% | 15710 |
| qwen/qwen3-coder-next | md_json | 75% | 75% | 75% | 75% | 88% | 8119 |
| qwen/qwen3-coder-next | mdx | 100% | 100% | 100% | 100% | 100% | 8905 |
| qwen/qwen3-coder-next | tsx | 0% | 0% | 63% | 0% | 0% | 10974 |

**Reference only (not weighted in recommendation):**

| Model | Format | Val pass (gen) | Render OK | Cite OK | str_replace | rewrite | Avg gen ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| particle-ai/particle-1 | tsx | 0% | 0% | 0% | 0% | 0% | 14052 |
| particle-ai/particle-1 | html | 38% | 38% | 0% | 0% | 13% | 13315 |
| particle-ai/particle-1 | mdx | 100% | 100% | 75% | 50% | 88% | 10873 |
| particle-ai/particle-1 | md_json | 100% | 100% | 100% | 38% | 50% | 11503 |
| mistralai/mistral-nemo | tsx | 63% | 25% | 100% | 25% | 50% | 11029 |
| mistralai/mistral-nemo | html | 0% | 0% | 100% | 0% | 0% | 11569 |
| mistralai/mistral-nemo | mdx | 88% | 88% | 63% | 88% | 100% | 9021 |
| mistralai/mistral-nemo | md_json | 75% | 75% | 75% | 88% | 88% | 7999 |

**OpenRouter:** 726 requests, ~$0.2533 estimated spend, 300 HTTP 429 backoffs. Key source: OPENAI_API_KEY.

Muse Ember: 32 cells completed (full 4×4×2 grid).

**Partial runs (HTTP 429 — no substitute model):** `google/gemma-4-31b-it:free` stopped after 7 cells (6 completed, 1 rate-limited error row); `z-ai/glm-5.3:free` has 23 cells, all recorded as rate-limited errors. Remaining models were run after `SPIKE_SKIP_MODELS` excluded Gemma/GLM from the queue.

### 4.2 Finalists head-to-head — Format A (TSX) vs Format B (HTML)

Same prompts, tasks, and edit tests; aggregate over primary-tier models (excludes particle/mistral reference).

| Metric | TSX (A) | HTML (B) |
| --- | --- | --- |
| Cells | 48 | 48 |
| Validator pass (gen) | 21% | 48% |
| Render OK (gen) | 8% | 48% |
| Cite OK | 42% | 46% |
| str_replace pass | 6% | 2% |
| rewrite pass | 21% | 42% |
| Avg gen latency (ms) | 27986 | 27285 |
| Composite pass rate | 19.6% | 37.1% |

**Head-to-head winner (composite):** `html` (TSX vs HTML on live cells).

---

## 5. Failure modes observed (harness + desk research)

| Format | Failure mode | Mitigation (phase 2) |
| --- | --- | --- |
| **A TSX** | Hallucinated imports, broken JSX, chart `useEffect` errors | Allowlist + esbuild; error boundary in frame; retry with Format D skeleton |
| **A TSX** | Extra networks / `fetch` in model output | Validator rejects; no `allow-same-origin` |
| **B HTML** | XSS-shaped tags, multiple scripts | Tag allowlist; single kit injection |
| **C MDX** | Invented components, HTML blobs | Strict component enum |
| **D md_json** | Invalid JSON fences, thin visuals | JSON repair prompt; optional post-pass TSX wrapper for presentation |
| **All** | Cite ids not in thread allowlist | Validator + strip + ask model to fix |

---

## 6. Phase 2 build plan

1. **Authoring format:** Live primary cells favor **MDX (C)**; **HTML (B)** wins the TSX-vs-HTML finalist head-to-head. Keep **A** TSX + `askPDF/canvas` kit for frontier/coder routes and desk-research alignment; default free-tier authoring should follow the live leader (MDX-shaped) or **B** if the product stays HTML-in-iframe only.
2. **Kit components:** `Cite`, `Card`, `Callout`, `Table`, `BarChart` (canvas or kit-driven), layout primitives — shipped only inside iframe bundle.
3. **Prompts:** Production-quality layout instructions (current spike prompts in `prompts/system-prompts.mjs`); no “small model” simplification.
4. **Validator:** Sucrase/AST import scan, cite id set, forbidden network APIs (reuse spike `format-lib/validators.mjs`).
5. **Repair:** On fail → optional auto-repair pass; fallback suggest Format D for machine repair, then re-wrap in TSX template.
6. **Rendering:** `CanvasSandboxFrame` from PR #140; `postMessage` cite bridge unchanged.
7. **Eval CI:** Check in anonymized benchmark outputs; run `npm run benchmark` nightly with secrets.

---

## 7. How to reproduce

```bash
cd spike/canvas-format-comparison
npm install
python3 corpus/extract_corpus.py
npm run smoke && npm run golden-screenshots && npm run test:pw

# Requires OPENAI_API_KEY or OPENROUTER_API_KEY (see run-with-openai-key.sh)
npm run benchmark
npm run screenshots
node update-research-doc.mjs
```

Iframe isolation baseline: `cd spike/canvas-rendering-sandbox && npm test` (12/12 per PR #140).

---

## Honesty / not verified

- **Live OpenRouter benchmark** completed on a Cloud Agent VM via `OPENAI_API_KEY` (726 requests, ~$0.25 on paid micro-routes; $0 on `:free` slugs). Gemma/GLM grids are **incomplete** due to 429 rate limits.
- Composite pass rates are **harness-strict** (validator + iframe render + cites + edit steps); they do not measure human visual quality (Muse Ember’s arena strength may not show up in cite/str_replace gates).
- WebDev / Design Arena scores are **noisy** and benchmark version varies; numbers cited from almanac/snapshot, not re-run by askPDF.
- **Particle / mistral-nemo** intentionally excluded from recommendation weighting per product direction.