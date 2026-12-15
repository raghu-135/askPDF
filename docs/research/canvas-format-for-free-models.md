# Deep Research canvas authoring format (free / open models)

**Status:** research spike (Dec 2025). **Production code unchanged.** Harness:
`spike/canvas-format-comparison/` (validators, corpus, OpenRouter runner) on top of
`spike/canvas-rendering-sandbox/` (sandboxed iframe from [PR #140](https://github.com/raghu-135/askPDF/pull/140)).

## Executive recommendation

**Adopt Format A — a single React TSX module importing a fixed `askPDF/canvas` kit (Cursor-artifact / Cursor-canvas shape)** for model authoring, rendered in the sandboxed iframe from PR #140. Prompt and kit should target **capable free and open models** (askPDF default `nvidia/nemotron-3.5-super-vl:free`, plus other strong free tiers), not legacy small instruct models.

Rationale (weighted toward strongest current free / open generators):

1. **Training alignment:** Claude Artifacts use `application/vnd.ant.react` with default-exported React + Tailwind ([Anthropic artifacts prompt](https://zerotwo.ai/prompts/system-prompts/anthropic/anthropic-claude-artifacts)); Cursor canvases are one `.canvas.tsx` with imports only from `cursor/canvas` ([AgentDocs canvas](https://agentdocs.page/docs/canvas)); v0 emits React + Tailwind + shadcn inside MDX `CodeProject` blocks ([v0 prompt mirror](https://github.com/dontriskit/awesome-ai-system-prompts/blob/main/v0/2025-08-11-prompt.md)). Frontier and strong open **coder** models are optimized for this shape.
2. **Open-model UI skill:** WebDev Arena / Code Arena rankings show top **open** web builders include **Qwen3-Coder** (~1365 Elo on legacy board) and **gpt-oss-120b** (~1093) ([Benchmark Almanac snapshot](https://www.benchmarkalmanac.com/benchmarks/webdev-arena/), [May 2025 leaderboard archive](https://web.archive.org/web/20250507220209/https:/web.lmarena.ai/leaderboard)). These are the right references for askPDF’s “generous free” direction even when served via near-zero paid routes on OpenRouter.
3. **UX ceiling:** TSX + kit supports layout, callouts, tables, and canvas-drawn charts with the best visual polish in the spike, while still allowing strict allowlisting + esbuild into the prebundled iframe runtime.

**Secondary path:** Format **D** (Markdown + fenced `askpdf` JSON blocks) for automatic **repair** when TSX validation fails (deterministic parse, easy cite rules). Do **not** make D the primary author format if the product goal is rich research canvases on strong free models.

**Do not optimize for:** `mistral-nemo`, `particle-1`, or sub-10B instruct models — keep them as minor regression references only (`SPIKE_REFERENCE=1`).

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
| `qwen/qwen3-coder-next` | Top open **coder** reference (paid micro-pricing on OR) |
| `openai/gpt-oss-120b` | Open-weight general/coding reference (paid micro-pricing) |

**Not on OpenRouter as `:free` at fetch time:** `qwen/qwen3-coder-*:free`, `openai/gpt-oss-120b:free`, `particle-ai/particle-1:free` (particle exists as paid `particle-ai/particle-1` only).

**Reference only (do not drive format choice):** `particle-ai/particle-1`, `mistralai/mistral-nemo`.

---

## 4. Live OpenRouter benchmark — status

| Item | Result |
| --- | --- |
| `OPENROUTER_API_KEY` in VM env | **NOT set** |
| `.env` `OPENAI_API_KEY` | **Empty** (placeholder) |
| OpenRouter requests run | **0** (aborted) |
| Estimated spend | **$0** |

The runner (`npm run benchmark`) exits early and writes `spike/canvas-format-comparison/results/latest.json` with `status: "aborted_no_api_key"`. **Re-run on a machine with secrets** to fill the score tables below.

### 4.1 Results table template (per model × format)

After a successful benchmark, aggregate with `node summarize-results.mjs`. Columns:

| Model (tier) | Format | Validator pass (gen) | Render OK (gen) | Cite OK | str_replace pass | rewrite pass | Avg gen latency ms | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| *pending live run* | | | | | | | | |

**Expected scoring dimensions:** validator pass rate, iframe render without error, citation ids ⊆ allowed set, str_replace + rewrite success, tokens/latency, PNG per cell (`npm run screenshots`).

**Variance:** runner repeats `paper_comparison_table` + `findings_summary_chart` for Nemotron default when `SPIKE_REPEAT` unset; set `SPIKE_REPEAT=1` for full double run.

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

1. **Authoring format:** Format **A** TSX + `askPDF/canvas` kit (Cursor-like surface, smaller than v0 multi-file).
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

# Requires OPENROUTER_API_KEY
npm run benchmark
npm run screenshots
node summarize-results.mjs
```

Iframe isolation baseline: `cd spike/canvas-rendering-sandbox && npm test` (12/12 per PR #140).

---

## Honesty / not verified

- **No live model outputs** were scored in the Cloud Agent VM used for this PR (missing API key).
- Nemotron / Gemma / GLM **free-tier** canvas quality vs TSX is **inferred** from arena rankings and format alignment, not measured here.
- WebDev Arena scores are **noisy** and benchmark version varies (legacy vs Code Arena); numbers cited from almanac/archive, not re-run by askPDF.
- **Particle / mistral-nemo** intentionally excluded from recommendation weighting per product direction.