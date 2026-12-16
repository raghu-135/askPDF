#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${OPENAI_API_KEY:-}" ]] && [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  OPENAI_API_KEY="$(node -e "
import { loadOpenRouterKey } from './format-lib/shared.mjs';
const k = loadOpenRouterKey();
if (k?.key) process.stdout.write(k.key);
")"
  export OPENAI_API_KEY
fi
if [[ -z "${OPENAI_API_KEY:-}" ]] && [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "MISSING API KEY: could not resolve OPENAI_API_KEY" >&2
  exit 2
fi
exec node run-benchmark.mjs "$@"