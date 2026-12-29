#!/usr/bin/env bash
# Materialize the pinned NousResearch/hermes-agent checkout for local Docker builds.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CONTRACT="${REPO_ROOT}/runtime_protocol/hermes_contract.py"
HERMES_REPOSITORY="$(grep -E '^HERMES_REPOSITORY\s*=' "$CONTRACT" | sed -E 's/.*"([^"]+)".*/\1/')"
HERMES_REVISION="$(grep -E '^HERMES_REVISION\s*=' "$CONTRACT" | sed -E 's/.*"([^"]+)".*/\1/')"

if [[ -z "${HERMES_REPOSITORY}" || -z "${HERMES_REVISION}" ]]; then
  echo "failed to read HERMES_REPOSITORY/HERMES_REVISION from ${CONTRACT}" >&2
  exit 1
fi

TARGET="${REPO_ROOT}/.vendor/hermes-agent"
mkdir -p "${REPO_ROOT}/.vendor"

if [[ ! -d "${TARGET}/.git" ]]; then
  git clone --filter=blob:none "${HERMES_REPOSITORY}" "${TARGET}"
fi

git -C "${TARGET}" fetch --depth 1 origin "${HERMES_REVISION}"
git -C "${TARGET}" checkout --detach "${HERMES_REVISION}"

echo "hermes-agent pinned at ${HERMES_REVISION} in ${TARGET}"