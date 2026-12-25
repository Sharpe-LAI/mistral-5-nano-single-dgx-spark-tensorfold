# shellcheck shell=bash disable=SC2034
# Shared configuration for the Mistral 5 Nano single-Spark TensorFold recipe.
# Environment variables win over model-config.env; config files are parsed as data.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG_FILE="${MODEL_CONFIG:-}"
if [[ -z "$CONFIG_FILE" ]]; then
  if [[ -f "$REPO_ROOT/model-config.env" ]]; then
    CONFIG_FILE="$REPO_ROOT/model-config.env"
  elif [[ -f "$REPO_ROOT/.env" ]]; then
    CONFIG_FILE="$REPO_ROOT/.env"
  else
    CONFIG_FILE="$REPO_ROOT/model-config.env"
  fi
fi

if [[ -f "$CONFIG_FILE" ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}
    _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}
      _value="${_value#"${_value%%[![:space:]]*}"}"
      _value="${_value%"${_value##*[![:space:]]}"}"
    fi
    if ! printenv "$_key" >/dev/null 2>&1; then
      export "$_key=$_value"
    fi
  done < "$CONFIG_FILE"
fi
unset _line _key _value CONFIG_FILE

# Official Mistral 5 Nano checkpoint. The pin is the snapshot used by the
# dedicated SM12.1 TensorFold NemoChonk backend; override it deliberately.
MODEL_ID="${MODEL_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
MODEL_REVISION="${MODEL_REVISION:-734979ee6f2e51b194a223139ce58b00f7a6dde2}"

# mtp uses the checkpoint's built-in three-token MTP head (recommended default).
# 0 disables drafting. dflash2 is an experimental external-drafter option.
DRAFTS="${DRAFTS:-mtp}"
DRAFTER_ID="${DRAFTER_ID:-TensorFold/NemoChonk-Nano-95B-A7B-DFlash2}"
DRAFTER_REVISION="${DRAFTER_REVISION:-58774b4a72a121a0ed1dfdb33de1504649b11a3f}"

# Docker and the dedicated TensorFold NemoChonk CUDA build.
TF_REPO="${TF_REPO:-https://github.com/ashhart/TensorFold.git}"
TF_REF="${TF_REF:-dcb30798b53d3b49da5f5bf829f9460ad80c9dcc}"
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
TF_RELEASE_VERSION="${TF_RELEASE_VERSION:-1.4.7}"
TF_RELEASE_URL="${TF_RELEASE_URL:-https://github.com/ashhart/TensorFold/releases/download/v${TF_RELEASE_VERSION}/tensorfold-${TF_RELEASE_VERSION}-linux-aarch64.tar.gz}"
TF_RELEASE_AARCH64_SHA256="${TF_RELEASE_AARCH64_SHA256:-6083bfb04371858f87b5a4f3831ffe34d89aadf2201f1fb4bae350241bc32571}"
TF_SM="${TF_SM:-121}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
IMAGE="${IMAGE:-tensorfold-nemochonk:main-${TF_REF:0:7}-sm${TF_SM}}"
export DF2_TUNE="${DF2_TUNE:-0}"
export GB10_PHASE2="${GB10_PHASE2:-0}"
export GB10_PHASE3="${GB10_PHASE3:-0}"
if [[ "$GB10_PHASE3" == 1 ]]; then
  export GB10_PHASE2=1
  export TF_NEMOCHONK_TC_GDP="${TF_NEMOCHONK_TC_GDP:-1}"
  export TF_NEMOCHONK_TC_MOE="${TF_NEMOCHONK_TC_MOE:-1}"
  export TF_NEMOCHONK_MX8_GDP="${TF_NEMOCHONK_MX8_GDP:-$TF_NEMOCHONK_TC_GDP}"
  export TF_NEMOCHONK_SPARSE_W2="${TF_NEMOCHONK_SPARSE_W2:-0}"
  export TF_NEMOCHONK_DECODE_OVERLAP="${TF_NEMOCHONK_DECODE_OVERLAP:-0}"
fi
# start.sh calls prepare.sh, which sources this file again with exported IMAGE.
_image_suffix=""
if [[ "$DF2_TUNE" == 1 ]]; then _image_suffix="-df2-v1"; fi
if [[ "$GB10_PHASE3" == 1 ]]; then
  _image_suffix+="-gb10-p3-v1"
elif [[ "$GB10_PHASE2" == 1 ]]; then
  _image_suffix+="-gb10-p2-v1"
fi
if [[ "$IMAGE" != *"$_image_suffix" ]]; then IMAGE+="$_image_suffix"; fi
unset _image_suffix
if [[ "$GB10_PHASE2" == 1 ]]; then
  export TF_NEMOCHONK_SPARSE_W2="${TF_NEMOCHONK_SPARSE_W2:-1}"
  export TF_NEMOCHONK_DECODE_OVERLAP="${TF_NEMOCHONK_DECODE_OVERLAP:-1}"
  export TF_NEMOCHONK_MX8_GDP="${TF_NEMOCHONK_MX8_GDP:-0}"
  export TF_NEMOCHONK_MX8_TRUNK="${TF_NEMOCHONK_MX8_TRUNK:-0}"
  export TF_NEMOCHONK_MX8_HEAD="${TF_NEMOCHONK_MX8_HEAD:-0}"
fi
CONTAINER_NAME="${CONTAINER_NAME:-nemochonk-nano-tf}"

# LAN access is the requested default. start.sh requires or generates an API key.
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-18300}"
SERVED_NAME="${SERVED_NAME:-nemochonk-nano-95b}"

# Serving defaults for a 128 GB DGX Spark/GX10.
CONTEXT="${CONTEXT:-1048576}"
PARALLEL="${PARALLEL:-1}"
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-16}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"

# Engine switches. These are passed through to the container.
export TF_NEMOCHONK_GRAPHS="${TF_NEMOCHONK_GRAPHS:-1}"
export TF_NEMOCHONK_SHORTLIST="${TF_NEMOCHONK_SHORTLIST:-1}"
export TF_NEMOCHONK_MTP="${TF_NEMOCHONK_MTP:-1}"
if [[ "$DF2_TUNE" == 1 ]]; then
  export TF_NEMOCHONK_DF2_SHORTLIST_VOCAB="${TF_NEMOCHONK_DF2_SHORTLIST_VOCAB:-32768}"
  export TF_NEMOCHONK_DF2_MAX_NODES="${TF_NEMOCHONK_DF2_MAX_NODES:-3}"
fi
export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-8}"
export TENSORFOLD_NO_UPDATE_CHECK="${TENSORFOLD_NO_UPDATE_CHECK:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"

# Storage and lifecycle.
HF_CACHE="${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}"
KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-nemochonk}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/nemochonk-nano-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-nemochonk/logs}"
API_KEY_FILE="${API_KEY_FILE:-$STATE_DIR/api_key}"
AUTO_GENERATE_API_KEY="${AUTO_GENERATE_API_KEY:-1}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-1800}"
STOP_TIMEOUT="${STOP_TIMEOUT:-30}"
FOREGROUND="${FOREGROUND:-0}"
DRY_RUN="${DRY_RUN:-0}"
PREPARE="${PREPARE:-auto}"
MEM_CHECK="${MEM_CHECK:-1}"
MEM_NEED_GIB="${MEM_NEED_GIB:-90}"
MIN_FREE_GB="${MIN_FREE_GB:-80}"

repo_cache_dir() {
  printf '%s/hub/models--%s' "$HF_CACHE" "${1//\//--}"
}

repo_rev() {
  local id=$1 pin=$2 rev=""
  if [[ -n "$pin" ]]; then
    printf '%s' "$pin"
    return
  fi
  local ref_file
  ref_file="$(repo_cache_dir "$id")/refs/main"
  if [[ -f "$ref_file" ]]; then
    IFS= read -r rev < "$ref_file" || true
    printf '%s' "${rev:-main}"
  else
    printf 'main'
  fi
}

snapshot_dir() {
  local id=$1 pin=$2 rev
  rev=$(repo_rev "$id" "$pin")
  printf '%s/snapshots/%s' "$(repo_cache_dir "$id")" "$rev"
}

model_snapshot() { snapshot_dir "$MODEL_ID" "$MODEL_REVISION"; }
drafter_snapshot() { snapshot_dir "$DRAFTER_ID" "$DRAFTER_REVISION"; }

log()  { printf '[%s] %s\n' "$(basename "$0")" "$*"; }
warn() { printf '[%s] WARNING: %s\n' "$(basename "$0")" "$*" >&2; }
die()  { printf '[%s] ERROR: %s\n' "$(basename "$0")" "$*" >&2; exit 1; }

hf_token_available() {
  if [[ -n "${HF_TOKEN:-}" || -n "${HUGGING_FACE_HUB_TOKEN:-}" || -n "${HUGGINGFACE_HUB_TOKEN:-}" ]]; then
    return 0
  fi
  local candidates=()
  if [[ -n "${HF_TOKEN_PATH:-}" ]]; then
    candidates+=("$HF_TOKEN_PATH")
  fi
  if [[ -n "${HF_HOME:-}" ]]; then
    candidates+=("$HF_HOME/token")
  fi
  candidates+=("${HF_CACHE:-$HOME/.cache/huggingface}/token" "$HOME/.cache/huggingface/token")
  local path
  for path in "${candidates[@]}"; do
    if [[ -n "$path" && -s "$path" ]]; then
      return 0
    fi
  done
  return 1
}

warn_if_no_hf_token() {
  if [[ "${HF_KEY_WARNING_SHOWN:-0}" == "1" ]]; then
    return 0
  fi
  if hf_token_available; then
    return 0
  fi
  HF_KEY_WARNING_SHOWN=1
  warn "No Hugging Face token detected; unauthenticated downloads can be slower or rate-limited. Set HF_TOKEN or run 'hf auth login' for faster downloads."
  return 0
}
