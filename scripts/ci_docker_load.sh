#!/usr/bin/env bash
# Pull pre-built CI images from GHCR and retag to local compose names.
set -euo pipefail

# shellcheck source=ci_common.sh
source "$(dirname "$0")/ci_common.sh"

usage() {
  echo "Usage: $0 [--group all|test-suite|hermes-runtime]" >&2
}

image_group="${ASKPDF_CI_IMAGE_GROUP:-all}"
while [ $# -gt 0 ]; do
  case "$1" in
    --group)
      shift
      image_group="${1:?--group requires a value}"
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

askpdf_ci_apply_image_group "$image_group"
echo "Loading CI image group: ${image_group} (${#ASKPDF_CI_IMAGE_TAGS[@]} tags)"

manifest="${ASKPDF_CI_IMAGE_MANIFEST:-/tmp/askpdf-ci-images.txt}"
if [ ! -f "$manifest" ]; then
  echo "missing image manifest: $manifest" >&2
  exit 1
fi

while IFS=$'\t' read -r local_tag remote_tag; do
  [ -n "$local_tag" ] || continue
  if ! askpdf_ci_tag_in_list "$local_tag" "${ASKPDF_CI_IMAGE_TAGS[@]}"; then
    continue
  fi
  echo "Pulling $remote_tag -> $local_tag"
  docker pull "$remote_tag"
  docker tag "$remote_tag" "$local_tag"
done <"$manifest"

for tag in "${ASKPDF_CI_IMAGE_TAGS[@]}"; do
  if ! docker image inspect "$tag" >/dev/null 2>&1; then
    echo "image not loaded: $tag" >&2
    exit 1
  fi
done

echo "CI image group '${image_group}' loaded (${#ASKPDF_CI_IMAGE_TAGS[@]} images)"