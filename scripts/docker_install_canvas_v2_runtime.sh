#!/usr/bin/env bash
# Install canvas-kit Node modules inside a container image (validate/compile subprocesses).
# Expects repo layout under ASKPDF_REPO_DIR (default /workspace):
#   canvas-kit/package-lock.json
#   scripts/canvas-v2-validate.mjs
#   scripts/canvas-v2-compile.mjs
set -euo pipefail
ROOT="${ASKPDF_REPO_DIR:-/workspace}"
KIT="${ROOT}/canvas-kit"
for path in "${KIT}/package-lock.json" \
  "${ROOT}/scripts/canvas-v2-validate.mjs" \
  "${ROOT}/scripts/canvas-v2-compile.mjs"; do
  if [ ! -e "$path" ]; then
    echo "docker_install_canvas_v2_runtime: missing ${path}" >&2
    exit 1
  fi
done
cd "${KIT}"
# Production omits devDependencies (esbuild is only needed to build iframe assets).
NPM_CI_FLAGS="${CANVAS_KIT_NPM_CI_FLAGS:---ignore-scripts --omit=dev}"
# shellcheck disable=SC2086
npm ci ${NPM_CI_FLAGS}
# Drop npm download cache from the image layer (canvas-kit node_modules remain).
rm -rf "${HOME}/.npm" /root/.npm 2>/dev/null || true
echo "docker_install_canvas_v2_runtime: ok (${NPM_CI_FLAGS})"