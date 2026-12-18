#!/usr/bin/env bash
# Shared helpers for GitHub Actions Docker CI.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export DOCKER_BUILDKIT="${DOCKER_BUILDKIT:-1}"
export COMPOSE_DOCKER_CLI_BUILD="${COMPOSE_DOCKER_CLI_BUILD:-1}"
export COMPOSE_PROFILES="${ASKPDF_CI_COMPOSE_PROFILES:-}"
export ASKPDF_BUILDKIT_CACHE_REF="${ASKPDF_BUILDKIT_CACHE_REF:-}"

COMPOSE_FILES=(-f docker-compose.yml -f docker-compose.integration.yml)

# Authoritative list of local image tags built and published for CI.
ASKPDF_CI_IMAGE_TAGS_ALL=(
  askpdf-rag-service
  askpdf-runtime-control-plane
  askpdf-langgraph-runtime
  askpdf-hermes-runtime
  askpdf-control-plane-tests
  askpdf-langgraph-runtime-tests
  askpdf-test-runner:ci
  askpdf-fake-llm:ci
  askpdf-hermes-gateway:ci
  askpdf-hermes-runtime:ci
)

# Default: full set (docker-build / publish / verify).
ASKPDF_CI_IMAGE_TAGS=("${ASKPDF_CI_IMAGE_TAGS_ALL[@]}")

# Per-downstream-job subsets (must stay in sync with run_tests.sh compose image checks).
ASKPDF_CI_IMAGE_GROUP_test_suite=(
  askpdf-rag-service
  askpdf-runtime-control-plane
  askpdf-langgraph-runtime
  askpdf-langgraph-runtime-tests
  askpdf-test-runner:ci
  askpdf-fake-llm:ci
)

ASKPDF_CI_IMAGE_GROUP_hermes_runtime=(
  askpdf-rag-service
  askpdf-langgraph-runtime
  askpdf-test-runner:ci
  askpdf-fake-llm:ci
  askpdf-hermes-gateway:ci
  askpdf-hermes-runtime:ci
)

askpdf_ci_tag_in_list() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    if [ "$item" = "$needle" ]; then
      return 0
    fi
  done
  return 1
}

# Set ASKPDF_CI_IMAGE_TAGS to the tags required for a downstream job group.
# Group names: all (default), test-suite, hermes-runtime.
askpdf_ci_apply_image_group() {
  local group="${1:-all}"
  case "$group" in
    all)
      ASKPDF_CI_IMAGE_TAGS=("${ASKPDF_CI_IMAGE_TAGS_ALL[@]}")
      ;;
    test-suite)
      ASKPDF_CI_IMAGE_TAGS=("${ASKPDF_CI_IMAGE_GROUP_test_suite[@]}")
      ;;
    hermes-runtime)
      ASKPDF_CI_IMAGE_TAGS=("${ASKPDF_CI_IMAGE_GROUP_hermes_runtime[@]}")
      ;;
    *)
      echo "unknown ASKPDF CI image group: $group" >&2
      return 1
      ;;
  esac
}

compose_env() {
  docker compose --env-file .env.ci "${COMPOSE_FILES[@]}" "$@"
}

main_compose() {
  COMPOSE_PROFILES="${ASKPDF_CI_MAIN_PROFILES:-}" compose_env "$@"
}

test_compose() {
  COMPOSE_PROFILES="${ASKPDF_CI_TEST_PROFILES:-test}" compose_env -p askpdf-test "$@"
}

runtime_compose() {
  local project="${1:-askpdf-ci-prefetch}"
  shift
  COMPOSE_PROFILES="${ASKPDF_CI_RUNTIME_PROFILES:-integration}" \
    compose_env -p "$project" "$@"
}