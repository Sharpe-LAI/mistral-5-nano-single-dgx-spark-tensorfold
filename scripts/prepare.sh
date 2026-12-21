#!/usr/bin/env bash
# Build the dedicated TensorFold image and download the official checkpoints.
# Safe to run repeatedly: existing image and complete snapshots are reused.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

usage() {
  cat <<'EOF'
Usage: scripts/prepare.sh [--rebuild] [--image-only] [--download-only]

  --rebuild        Rebuild the Docker image without using the build cache.
  --image-only     Build the image but do not download model weights.
  --download-only  Download weights but do not build the image.
  -h, --help       Show this help.
EOF
}

REBUILD=0
DO_IMAGE=1
DO_DOWNLOAD=1
while (($#)); do
  case "$1" in
    --rebuild) REBUILD=1 ;;
    --image-only) DO_DOWNLOAD=0 ;;
    --download-only) DO_IMAGE=0 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
  shift
done

[[ "$HF_CACHE" = /* && "$KERNEL_CACHE" = /* ]] || die "HF_CACHE and KERNEL_CACHE must be absolute paths"
mkdir -p "$HF_CACHE" "$KERNEL_CACHE" "$STATE_DIR" "$LOG_DIR"

free_gb() {
  df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9' || true
}

build_image() {
  command -v docker >/dev/null 2>&1 || die "Docker is required to build the image"

  local have_ref have_sm
  have_ref=$(docker image inspect -f '{{index .Config.Labels "tf.ref"}}' "$IMAGE" 2>/dev/null || true)
  have_sm=$(docker image inspect -f '{{index .Config.Labels "tf.sm"}}' "$IMAGE" 2>/dev/null || true)
  if (( ! REBUILD )) && [[ "$have_ref" == "$TF_REF" && "$have_sm" == "$TF_SM" ]]; then
    log "Image $IMAGE is already built for TensorFold ${TF_REF:0:7}, SM$TF_SM"
    return
  fi

  log "Building $IMAGE (this can take a while on the first run)"
  docker build \
    --build-arg "BASE_IMAGE=$BASE_IMAGE" \
    --build-arg "TF_REPO=$TF_REPO" \
    --build-arg "TF_REF=$TF_REF" \
    --build-arg "ZIG_VERSION=$ZIG_VERSION" \
    --build-arg "ZIG_SHA256=$ZIG_SHA256" \
    --build-arg "TF_SM=$TF_SM" \
    --build-arg "TF_RELEASE_URL=$TF_RELEASE_URL" \
    --build-arg "TF_RELEASE_AARCH64_SHA256=$TF_RELEASE_AARCH64_SHA256" \
    -t "$IMAGE" \
    "$REPO_ROOT"
  log "Built $IMAGE"
}

download_repo() {
  local repo_id=$1 rev=$2 label=$3 need_file=$4
  local sub
  sub=$(snapshot_dir "$repo_id" "$rev")
  if [[ -n "$rev" && -f "$sub/$need_file" ]]; then
    log "$label is already cached: $repo_id @ ${rev:0:8}"
    return
  fi

  log "Downloading $label: $repo_id${rev:+@$rev}"
  if command -v hf >/dev/null 2>&1; then
    local args=(download "$repo_id" --cache-dir "$HF_CACHE/hub")
    [[ -n "$rev" ]] && args+=(--revision "$rev")
    hf "${args[@]}"
  elif command -v python3 >/dev/null 2>&1; then
    HF_REPO="$repo_id" HF_REV="$rev" HF_CACHE_DIR="$HF_CACHE/hub" python3 - <<'PY'
import os
from huggingface_hub import snapshot_download

kwargs = {
    "repo_id": os.environ["HF_REPO"],
    "cache_dir": os.environ["HF_CACHE_DIR"],
}
if os.environ["HF_REV"]:
    kwargs["revision"] = os.environ["HF_REV"]
snapshot_download(**kwargs)
PY
  else
    die "Install the Hugging Face CLI (hf) or Python huggingface_hub to download $label"
  fi
}

if (( DO_IMAGE )); then
  build_image
fi

if (( DO_DOWNLOAD )); then
  model_sub=$(model_snapshot)
  if [[ ! -f "$model_sub/params.json" || ! -f "$model_sub/consolidated.safetensors.index.json" ]]; then
    avail=$(free_gb "$HF_CACHE")
    if [[ -n "$avail" && "$avail" -lt "$MIN_FREE_GB" ]]; then
      die "Only $avail GB free on $HF_CACHE; at least $MIN_FREE_GB GB is recommended for the official checkpoint"
    fi
    download_repo "$MODEL_ID" "$MODEL_REVISION" "Mistral 5 Nano checkpoint" "params.json"
  else
    log "Mistral 5 Nano checkpoint is already cached: $model_sub"
  fi

  if [[ "$DRAFTS" == "dflash2" ]]; then
    drafter_sub=$(drafter_snapshot)
    if [[ ! -f "$drafter_sub/config.json" || ! -f "$drafter_sub/model.safetensors" ]]; then
      download_repo "$DRAFTER_ID" "$DRAFTER_REVISION" "DFlash2 drafter" "model.safetensors"
    else
      log "DFlash2 drafter is already cached: $drafter_sub"
    fi
  fi

  model_sub=$(model_snapshot)
  [[ -f "$model_sub/params.json" && -f "$model_sub/consolidated.safetensors.index.json" ]] || \
    die "The downloaded Mistral snapshot is incomplete: $model_sub"
  if [[ "$DRAFTS" == "dflash2" ]]; then
    drafter_sub=$(drafter_snapshot)
    [[ -f "$drafter_sub/config.json" && -f "$drafter_sub/model.safetensors" ]] || \
      die "The downloaded DFlash2 snapshot is incomplete: $drafter_sub"
  fi
fi

log "Preparation complete"
log "Model snapshot: $(model_snapshot)"
if [[ "$DRAFTS" == "dflash2" ]]; then
  log "Drafter snapshot: $(drafter_snapshot)"
fi
