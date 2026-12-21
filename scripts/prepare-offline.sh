#!/usr/bin/env bash
# Run on an online machine to create one compressed offline bundle.
# macOS/Linux: Bash. Windows: Git Bash or WSL; native Windows can call
# scripts/offline_bundle.py create directly with Python 3.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."
source ./scripts/config.sh

usage() {
  cat <<'EOF'
Usage: scripts/prepare-offline.sh [--output FILE.tar.gz] [--image-archive FILE.tar] [--skip-prepare]

  --output FILE       Output bundle path (default: ./mistral-5-nano-offline.tar.gz).
  --image-archive     Use an existing docker save archive instead of docker save.
  --model-cache       Use a non-default HF cache directory.
  --skip-prepare      Do not download weights or build a missing image.
  -h, --help          Show this help.

The bundle contains the required HF cache directories, image.tar, and bundle.json.
On macOS/Windows, a compatible local image or --image-archive is required because
the CUDA image is built on Linux. Native Windows users can invoke offline_bundle.py
with Python 3 directly.
EOF
}

OUTPUT="$PWD/mistral-5-nano-offline.tar.gz"
IMAGE_ARCHIVE=""
SKIP_PREPARE=0
MODEL_CACHE=""
while (($#)); do
  case "$1" in
    --output)
      (($# >= 2)) || die "--output requires a path"
      OUTPUT=$2
      shift 2
      ;;
    --image-archive)
      (($# >= 2)) || die "--image-archive requires a path"
      IMAGE_ARCHIVE=$2
      shift 2
      ;;
    --model-cache)
      (($# >= 2)) || die "--model-cache requires a path"
      MODEL_CACHE=$2
      shift 2
      ;;
    --skip-prepare)
      SKIP_PREPARE=1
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
command -v python3 >/dev/null 2>&1 || die "Python 3 is required"

if (( ! SKIP_PREPARE )); then
  ./scripts/prepare.sh --download-only
fi

image_ready() {
  command -v docker >/dev/null 2>&1 || return 1
  local ref sm
  ref=$(docker image inspect -f '{{index .Config.Labels "tf.ref"}}' "$IMAGE" 2>/dev/null || true)
  sm=$(docker image inspect -f '{{index .Config.Labels "tf.sm"}}' "$IMAGE" 2>/dev/null || true)
  [[ "$ref" == "$TF_REF" && "$sm" == "$TF_SM" ]]
}

if [[ -z "$IMAGE_ARCHIVE" ]] && ! image_ready; then
  if [[ "$(uname -s 2>/dev/null || echo unknown)" == "Linux" && "$SKIP_PREPARE" == "0" ]]; then
    ./scripts/prepare.sh --image-only
  else
    die "No compatible local Docker image. Build the image on Linux or provide --image-archive"
  fi
fi
if [[ -n "$IMAGE_ARCHIVE" && ! -f "$IMAGE_ARCHIVE" ]]; then
  die "Image archive does not exist: $IMAGE_ARCHIVE"
fi

bundle_args=(
  create
  --hf-cache "$HF_CACHE"
  --model-id "$MODEL_ID"
  --model-revision "$MODEL_REVISION"
  --drafter-id "$DRAFTER_ID"
  --drafter-revision "$DRAFTER_REVISION"
  --drafts "$DRAFTS"
  --image "$IMAGE"
  --tf-ref "$TF_REF"
  --tf-sm "$TF_SM"
  --output "$OUTPUT"
)
if [[ -n "$IMAGE_ARCHIVE" ]]; then
  bundle_args+=(--image-archive "$IMAGE_ARCHIVE")
fi
python3 "$REPO_ROOT/scripts/offline_bundle.py" "${bundle_args[@]}"
