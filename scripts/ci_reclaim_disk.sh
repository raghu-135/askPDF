#!/usr/bin/env bash
# Reclaim CI runner disk: optional hosted-runner bloat + stopped Compose projects.
set -euo pipefail

usage() {
  echo "Usage: $0 [--runner-only|--docker-only|--all]" >&2
}

mode="${ASKPDF_CI_RECLAIM_MODE:-all}"
while [ $# -gt 0 ]; do
  case "$1" in
    --runner-only)
      mode=runner
      ;;
    --docker-only)
      mode=docker
      ;;
    --all)
      mode=all
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
  shift
done

if [ "$mode" = "all" ] || [ "$mode" = "runner" ]; then
  bash "$(dirname "$0")/ci_reclaim_runner_disk.sh"
fi

if [ "$mode" = "all" ] || [ "$mode" = "docker" ]; then
  echo "ci_reclaim_disk: docker cleanup before"
  df -h / || true
  COMPOSE_FILES=(-f docker-compose.yml -f docker-compose.integration.yml)
  docker compose "${COMPOSE_FILES[@]}" -p askpdf-test --profile test down --volumes --remove-orphans 2>/dev/null || true
  for project in askpdf-runtime-integration-test askpdf-hermes-ci askpdf-ci-prefetch; do
    COMPOSE_PROFILES=integration docker compose "${COMPOSE_FILES[@]}" -p "$project" down --volumes --remove-orphans 2>/dev/null || true
  done
  # Dangling layers only; never `prune -af` (would delete pre-built CI tags with no
  # running containers after compose down).
  docker image prune -f 2>/dev/null || true
  docker builder prune -af 2>/dev/null || true
  for disposable_tag in \
    askpdf-rag-service-smoke:local \
    askpdf-runtime-control-plane \
    askpdf-langgraph-runtime-tests; do
    docker image rm -f "$disposable_tag" 2>/dev/null || true
  done
  echo "ci_reclaim_disk: docker cleanup after"
  df -h / || true
fi