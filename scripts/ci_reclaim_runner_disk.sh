#!/usr/bin/env bash
# Reclaim preinstalled ubuntu-latest runner disk (safe no-ops outside GitHub Actions).
set -euo pipefail

if [ "${GITHUB_ACTIONS:-}" != "true" ]; then
  echo "ci_reclaim_runner_disk: skipping (GITHUB_ACTIONS is not true)"
  exit 0
fi

echo "ci_reclaim_runner_disk: before"
df -h / || true

remove_path() {
  local path="$1"
  if [ -e "$path" ]; then
    echo "ci_reclaim_runner_disk: removing $path"
    sudo rm -rf "$path" || true
  fi
}

# Large toolchains not needed for askPDF CI (docker-based tests).
remove_path /usr/share/dotnet
remove_path /usr/local/lib/android
remove_path /opt/ghc
remove_path /opt/hostedtoolcache/CodeQL
remove_path /usr/local/share/boost
remove_path /usr/share/swift
remove_path /usr/local/share/chromium
remove_path /usr/local/share/powershell
remove_path /opt/microsoft/msedge
remove_path /usr/local/share/vcpkg

echo "ci_reclaim_runner_disk: after"
df -h / || true