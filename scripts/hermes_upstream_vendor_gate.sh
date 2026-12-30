#!/usr/bin/env sh
set -eu

VENDOR_ROOT="${1:-.vendor/hermes-agent}"
if [ ! -d "${VENDOR_ROOT}/.git" ]; then
  echo "Hermes upstream checkout is missing at ${VENDOR_ROOT}." >&2
  echo "Run: bash scripts/ensure_hermes_upstream_clone.sh" >&2
  exit 1
fi