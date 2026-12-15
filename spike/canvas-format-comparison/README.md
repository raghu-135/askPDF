# SPIKE — canvas authoring format comparison (throwaway)

Extends [canvas-rendering-sandbox](../canvas-rendering-sandbox/) iframe harness with validators and
OpenRouter live benchmarks for formats A–D.

```bash
cd spike/canvas-format-comparison
npm install
python3 corpus/extract_corpus.py
npm run smoke
npm run golden-screenshots   # PNGs under screenshots/
```

## Live OpenRouter benchmark

Requires `OPENROUTER_API_KEY` (or `.env` `OPENAI_API_KEY` copied from secrets).

```bash
# Primary free + open reference models (default)
npm run benchmark

# Include particle / mistral-nemo reference only
SPIKE_REFERENCE=1 npm run benchmark

npm run screenshots
node summarize-results.mjs
```

Models weighted for **strongest current free** tiers on OpenRouter (Dec 2025); see
`docs/research/canvas-format-for-free-models.md`.