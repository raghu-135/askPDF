#!/usr/bin/env bash
# Single entry to install (npm ci), build iframe runtime into frontend/public, and test.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/canvas-kit"
npm ci --ignore-scripts
npm run build
npm test