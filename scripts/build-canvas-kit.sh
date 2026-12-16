#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/canvas-kit"
if [ ! -d node_modules ]; then
  npm ci --ignore-scripts
fi
npm run build
npm test