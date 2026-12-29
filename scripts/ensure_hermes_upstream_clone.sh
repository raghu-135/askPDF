#!/usr/bin/env bash
# Materialize the pinned NousResearch/hermes-agent checkout for local Docker builds.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

read -r HERMES_REPOSITORY HERMES_REVISION <<EOF
$(python3 - <<'PY'
from runtime_protocol.hermes_contract import HERMES_REPOSITORY, HERMES_REVISION
print(HERMES_REPOSITORY)
print(HERMES_REVISION)
PY
)
EOF

TARGET="${REPO_ROOT}/.vendor/hermes-agent"
mkdir -p "${REPO_ROOT}/.vendor"

if [[ ! -d "${TARGET}/.git" ]]; then
  git clone --filter=blob:none "${HERMES_REPOSITORY}" "${TARGET}"
fi

git -C "${TARGET}" fetch --depth 1 origin "${HERMES_REVISION}"
git -C "${TARGET}" checkout --detach "${HERMES_REVISION}"

echo "hermes-agent pinned at ${HERMES_REVISION} in ${TARGET}"