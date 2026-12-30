#!/usr/bin/env bash
# Start Mistral 5 Nano with the dedicated TensorFold NemoChonk CUDA server.
# Usage: ./start.sh [restart] [extra tensorfold-nemochonk serve arguments]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

usage() {
  cat <<'EOF'
Usage: ./start.sh [restart] [extra serve arguments]

  ./start.sh                 Build/prepare if needed, then start in the background.
  ./start.sh restart         Restart with the current configuration.
  ./start.sh --context 262144
  GB10_PROFILE=stock ./start.sh restart
  DRAFTS=0 ./start.sh restart
  CYBER=1 ./start.sh restart
  DRY_RUN=1 ./start.sh       Print the Docker command without changing anything.
  FOREGROUND=1 ./start.sh    Follow container logs until the server exits.

Extra arguments are appended after the defaults, so later values win.
Run ./stop.sh to stop and remove the container. See README.md for configuration.
EOF
}

MODE=start
case "${1:-}" in
  restart) MODE=restart; shift ;;
  help|-h|--help) usage; exit 0 ;;
esac

USER_ARGS=("$@")
# Extra serve arguments have the last word. Select the compatible image
# before sourcing config.sh so prepare.sh and the runtime use the same tag.
for ((i=0; i<${#USER_ARGS[@]}; i++)); do
  case "${USER_ARGS[i]}" in
    -h|--help) usage; exit 0 ;;
    --no-drafts|--drafter|--drafter=*) export GB10_PROFILE=stock ;;
    --parallel) [[ "${USER_ARGS[i+1]:-}" == 1 ]] || export GB10_PROFILE=stock ;;
    --parallel=1) ;;
    --parallel=*) export GB10_PROFILE=stock ;;
  esac
done

source ./scripts/config.sh

[[ "$DRAFTS" =~ ^(mtp|0|dflash2)$ ]] || die "DRAFTS must be mtp, 0, or dflash2 (got $DRAFTS)"
[[ "$CONTEXT" =~ ^[1-9][0-9]*$ && "$CONTEXT" -le 1048576 ]] || die "CONTEXT must be 1..1048576"
[[ "$PARALLEL" =~ ^[1-8]$ ]] || die "PARALLEL must be 1..8"
[[ "$PROMPT_CACHE_GIB" =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "PROMPT_CACHE_GIB must be a non-negative number"
[[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]] || die "MAX_TOKENS must be a positive integer"
[[ "$PORT" =~ ^[0-9]+$ && "$PORT" -ge 1 && "$PORT" -le 65535 ]] || die "PORT must be 1..65535"
[[ "$HF_CACHE" = /* && "$KERNEL_CACHE" = /* ]] || die "HF_CACHE and KERNEL_CACHE must be absolute paths"

if [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]] && [[ -z "${TENSORFOLD_API_KEY:-}" ]]; then
  if [[ "$DRY_RUN" == "1" ]]; then
    printf 'API key: will be generated on the first real start\n'
  elif [[ "$AUTO_GENERATE_API_KEY" == "1" ]]; then
    command -v python3 >/dev/null 2>&1 || die "Python 3 is required to generate an API key"
    mkdir -p "$STATE_DIR"
    if [[ -s "$API_KEY_FILE" ]]; then
      IFS= read -r TENSORFOLD_API_KEY < "$API_KEY_FILE" || true
    fi
    if [[ -z "${TENSORFOLD_API_KEY:-}" ]]; then
      TENSORFOLD_API_KEY=$(python3 -c 'import secrets; print(secrets.token_hex(32))')
      (umask 077; printf '%s\n' "$TENSORFOLD_API_KEY" > "$API_KEY_FILE")
    fi
    export TENSORFOLD_API_KEY
    log "API key is stored in $API_KEY_FILE"
  else
    die "Non-loopback access requires TENSORFOLD_API_KEY or AUTO_GENERATE_API_KEY=1"
  fi
fi
if [[ "$DRY_RUN" != "1" && ( "$HOST" == "0.0.0.0" || "$HOST" == "::" ) && -z "${TENSORFOLD_API_KEY:-}" ]]; then
  die "Refusing a non-loopback bind without TENSORFOLD_API_KEY"
fi

API_HOST="$HOST"
[[ "$API_HOST" == "0.0.0.0" || "$API_HOST" == "::" ]] && API_HOST=127.0.0.1
[[ "$API_HOST" == *:* ]] && API_HOST="[$API_HOST]"
URL="http://$API_HOST:$PORT"

model_sub=$(model_snapshot)
model_rel=${model_sub#"$HF_CACHE"/}
[[ "$model_rel" != "$model_sub" ]] || die "HF_CACHE must be an absolute path"
MODEL_ARG="/root/.cache/huggingface/$model_rel"

SERVE_ARGS=(
  --context "$CONTEXT"
  --parallel "$PARALLEL"
  --prompt-cache-gib "$PROMPT_CACHE_GIB"
  --max-tokens "$MAX_TOKENS"
  --temperature "$TEMPERATURE"
  --top-p "$TOP_P"
  --top-k "$TOP_K"
)
if [[ "$GB10_TREE_MTP" == 1 ]]; then
  SERVE_ARGS+=(--thinking --reasoning-effort high)
fi
if [[ "$DRAFTS" == "0" ]]; then
  SERVE_ARGS+=(--no-drafts)
elif [[ "$DRAFTS" == "dflash2" ]]; then
  drafter_sub=$(drafter_snapshot)
  drafter_rel=${drafter_sub#"$HF_CACHE"/}
  [[ "$drafter_rel" != "$drafter_sub" ]] || die "HF_CACHE must be an absolute path"
  SERVE_ARGS+=(--drafter "/root/.cache/huggingface/$drafter_rel")
fi

ENV_ARGS=(-e "HF_HUB_OFFLINE=$HF_HUB_OFFLINE")
while IFS='=' read -r name _; do
  case "$name" in
    TENSORFOLD_API_KEY) ;;
    TENSORFOLD_*|TF_*) ENV_ARGS+=(-e "$name=${!name}") ;;
  esac
done < <(env)
KEY_ARGS=()
if [[ -n "${TENSORFOLD_API_KEY:-}" ]]; then
  export TENSORFOLD_API_KEY
fi
if [[ -n "${TENSORFOLD_API_KEY:-}" || "$HOST" == "0.0.0.0" || "$HOST" == "::" ]]; then
  KEY_ARGS=(-e TENSORFOLD_API_KEY)
fi

RUN_CMD=(
  docker run -d --name "$CONTAINER_NAME"
  --gpus all --ipc=host --network host
  --ulimit memlock=-1 --ulimit stack=67108864
  "${ENV_ARGS[@]}" "${KEY_ARGS[@]}"
  -v "$HF_CACHE:/root/.cache/huggingface:ro"
  -v "$KERNEL_CACHE:/cache"
  "$IMAGE"
  serve "$MODEL_ARG"
  --name "$SERVED_NAME" --host "$HOST" --port "$PORT"
  "${SERVE_ARGS[@]}" "${USER_ARGS[@]}"
)

log "Profile $GB10_PROFILE · image $IMAGE"
if [[ "$GB10_TREE_MTP" == 1 && "$TOP_K" == 0 ]]; then
  warn "TOP_K=0 disables GPU top-k by default. Use TOP_K=20 for the benchmark settings."
fi
if [[ "$DRY_RUN" == "1" ]]; then
  if [[ -n "$MODEL_REVISION" ]]; then
    printf 'Model: %s @ %s\n' "$MODEL_ID" "${MODEL_REVISION:0:8}"
  else
    printf 'Model: %s (main)\n' "$MODEL_ID"
  fi
  printf 'Drafts: %s; API: %s; container: %s\n' "$DRAFTS" "$URL" "$CONTAINER_NAME"
  printf '[dry-run]\n  '
  printf '%q ' "${RUN_CMD[@]}"
  printf '\n'
  exit 0
fi

command -v docker >/dev/null 2>&1 || die "Docker is not installed"
command -v curl >/dev/null 2>&1 || die "curl is required for health checks"
command -v python3 >/dev/null 2>&1 || die "Python 3 is required for the smoke test"
mkdir -p "$KERNEL_CACHE" "$STATE_DIR" "$LOG_DIR"
if command -v flock >/dev/null 2>&1; then
  exec 8>"$STATE_DIR/start.lock"
  flock -n 8 || die "Another start.sh is already running"
fi

running() {
  [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == "true" ]]
}

if [[ "$MODE" == "start" ]] && running; then
  log "$CONTAINER_NAME is already running; use ./start.sh restart or ./stop.sh"
  exit 0
fi

if [[ "$PREPARE" != "0" ]]; then
  ./scripts/prepare.sh
fi

image_matches || die "Missing or incompatible image $IMAGE for $GB10_PROFILE. Run scripts/prepare.sh --image-only"
python3 "$REPO_ROOT/scripts/validate_checkpoint.py" "$model_sub" mistral || \
  die "Model snapshot is incomplete or invalid: $model_sub; run scripts/prepare.sh to repair it"
if [[ "$DRAFTS" == "dflash2" ]]; then
  python3 "$REPO_ROOT/scripts/validate_checkpoint.py" "$drafter_sub" drafter || \
    die "Drafter snapshot is incomplete or invalid: $drafter_sub; run scripts/prepare.sh to repair it"
fi

if [[ "$MODE" == "restart" ]] && running; then
  ./stop.sh
fi
if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  docker logs "$CONTAINER_NAME" > "$LOG_DIR/$(date +%Y%m%d-%H%M%S).log" 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null
fi

if command -v ss >/dev/null 2>&1; then
  if ss -ltn "sport = :$PORT" 2>/dev/null | awk 'NR > 1 { found=1 } END { exit !found }'; then
    die "Port $PORT is already in use"
  fi
fi

if [[ "$MEM_CHECK" == "1" && -r /proc/meminfo ]]; then
  avail_gib=$(awk '/^MemAvailable:/ { print int($2 / 1048576) }' /proc/meminfo)
  if (( avail_gib < MEM_NEED_GIB )); then
    die "Only $avail_gib GiB MemAvailable; this configuration needs about $MEM_NEED_GIB GiB (set MEM_CHECK=0 to override)"
  fi
fi

log "Starting $CONTAINER_NAME on $URL"
"${RUN_CMD[@]}" >/dev/null

if [[ "$FOREGROUND" == "1" ]]; then
  trap './stop.sh; exit 130' INT TERM
  docker logs -f "$CONTAINER_NAME" || true
  exit "$(docker inspect -f '{{.State.ExitCode}}' "$CONTAINER_NAME" 2>/dev/null || echo 1)"
fi

log "Waiting up to ${WAIT_TIMEOUT}s for /health"
started=$SECONDS
until curl -sf --max-time 5 "$URL/health" >/dev/null 2>&1; do
  if ! running; then
    docker logs --tail 40 "$CONTAINER_NAME" 2>&1 || true
    die "The server exited before becoming ready"
  fi
  if (( SECONDS - started >= WAIT_TIMEOUT )); then
    docker logs --tail 40 "$CONTAINER_NAME" 2>&1 || true
    die "Server did not become ready within ${WAIT_TIMEOUT}s"
  fi
  sleep 3
done

served=$(curl -sf --max-time 10 "$URL/v1/models" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null || printf '%s' "$SERVED_NAME")
if ! python3 "$REPO_ROOT/tools/smoke.py" --url "$URL" --model "$served" --max-tokens 32; then
  warn "Smoke test failed; the container is still running for inspection: docker logs -f $CONTAINER_NAME"
  exit 1
fi

log "Mistral 5 Nano is live at $URL/v1 (model: $served)"
log "Logs: docker logs -f $CONTAINER_NAME"
log "Restart: ./start.sh restart | Stop: ./stop.sh | Status: ./status.sh"
