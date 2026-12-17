#!/usr/bin/env bash
# Single entry to install (npm ci), build iframe runtime into frontend/public, and test.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/canvas-kit"
if [ "${CANVAS_KIT_SKIP_NPM_CI:-}" != "1" ]; then
  npm ci --ignore-scripts
fi
npm run build
npm test