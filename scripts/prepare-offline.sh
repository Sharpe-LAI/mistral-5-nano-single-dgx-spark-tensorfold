#!/usr/bin/env bash
# Prepare a model and Docker image for a device without internet access.
# This script never downloads weights, builds the engine, or contacts a registry.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

usage() {
  cat <<'EOF'
Usage: scripts/prepare-offline.sh [--model-cache PATH] [--image-archive PATH] [--validate-only]

  --model-cache PATH     HF cache containing hub/models--... directories.
  --image-archive PATH   docker save archive to load if the image is missing/stale.
  --validate-only        Validate the local model and skip Docker image handling.
  -h, --help             Show this help.

The default HF_CACHE is used when --model-cache is omitted. The image must have
labels matching TF_REF and TF_SM from scripts/config.sh. After preparation, start with:
  HF_HUB_OFFLINE=1 PREPARE=0 ./start.sh
EOF
}

MODEL_CACHE=""
IMAGE_ARCHIVE=""
VALIDATE_ONLY=0
while (($#)); do
  case "$1" in
    --model-cache)
      (($# >= 2)) || die "--model-cache requires a path"
      MODEL_CACHE=$2
      shift 2
      ;;
    --image-archive)
      (($# >= 2)) || die "--image-archive requires a path"
      IMAGE_ARCHIVE=$2
      shift 2
      ;;
    --validate-only)
      VALIDATE_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

if [[ -n "$MODEL_CACHE" ]]; then
  [[ "$MODEL_CACHE" = /* ]] || die "--model-cache must be an absolute path"
  HF_CACHE="$MODEL_CACHE"
  export HF_CACHE
fi
# Make the offline intent explicit even if model-config.env says otherwise.
export HF_HUB_OFFLINE=1
command -v python3 >/dev/null 2>&1 || die "Python 3 is required to validate the local checkpoint"

model_sub=$(model_snapshot)
if ! python3 "$REPO_ROOT/scripts/validate_checkpoint.py" "$model_sub" mistral; then
  die "Offline model snapshot is missing or incomplete: $model_sub. Copy the complete HF cache repository directory, including blobs, and retry"
fi
if [[ "$DRAFTS" == "dflash2" ]]; then
  drafter_sub=$(drafter_snapshot)
  if ! python3 "$REPO_ROOT/scripts/validate_checkpoint.py" "$drafter_sub" drafter; then
    die "Offline DFlash2 snapshot is missing or incomplete: $drafter_sub"
  fi
fi
log "Offline model validation complete: $model_sub"

if (( VALIDATE_ONLY )); then
  log "Validation-only mode: Docker image handling skipped"
  exit 0
fi

command -v docker >/dev/null 2>&1 || die "Docker is required to prepare the offline image"
image_matches() {
  local ref sm
  ref=$(docker image inspect -f '{{index .Config.Labels "tf.ref"}}' "$IMAGE" 2>/dev/null || true)
  sm=$(docker image inspect -f '{{index .Config.Labels "tf.sm"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$ref" == "$TF_REF" && "$sm" == "$TF_SM" ]]
}

if ! image_matches; then
  if [[ -z "$IMAGE_ARCHIVE" ]]; then
    die "Image $IMAGE is missing or has the wrong TensorFold revision. Provide --image-archive with a docker save archive"
  fi
  [[ -f "$IMAGE_ARCHIVE" ]] || die "Image archive does not exist: $IMAGE_ARCHIVE"
  log "Loading Docker image from local archive: $IMAGE_ARCHIVE"
  docker load -i "$IMAGE_ARCHIVE"
fi

if ! image_matches; then
  die "The loaded image does not match $IMAGE with TF_REF=$TF_REF and TF_SM=$TF_SM"
fi
log "Offline image is ready: $IMAGE"
log "Start offline with: HF_HUB_OFFLINE=1 PREPARE=0 ./start.sh"
