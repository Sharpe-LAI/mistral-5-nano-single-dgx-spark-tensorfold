#!/usr/bin/env bash
# Restarts the service. Run only on a dedicated, idle Spark.
set -euo pipefail
cd "$(dirname "$0")/.."
export DRAFTS=dflash2 FOREGROUND=0 TF_NEMOCHONK_SHORTLIST=1

profile() (
  export DF2_TUNE="$1" TF_NEMOCHONK_DF2_MAX_NODES="$2" TF_NEMOCHONK_DF2_SHORTLIST_VOCAB="$3"
  echo "## $4"
  ./start.sh restart
  source scripts/config.sh
  if [[ "$DRY_RUN" == 1 ]]; then return; fi
  if [[ -z "${TENSORFOLD_API_KEY:-}" && -s "$API_KEY_FILE" ]]; then
    TENSORFOLD_API_KEY=$(<"$API_KEY_FILE")
  fi
  export TENSORFOLD_API_KEY
  local host="$HOST"
  if [[ "$host" == 0.0.0.0 || "$host" == :: ]]; then host=127.0.0.1; fi
  if [[ "$host" == *:* ]]; then host="[$host]"; fi
  local url="http://$host:$PORT"
  python3 tools/check.py --url "$url" --model "$SERVED_NAME" --drafted
  python3 tools/rounds.py --url "$url" --model "$SERVED_NAME" --label "$4" \
    --no-thinking --runs "${RUNS:-5}" --max-tokens 256 --mtp on
)

# Build before interrupting the existing service.
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  DF2_TUNE=1 ./scripts/prepare.sh --image-only
fi
profile 1 15 32768 "Shortlist 32K, 15 nodes"
profile 1 3 32768 "Shortlist 32K, 3 nodes"
profile 1 3 65536 "Shortlist 64K, 3 nodes"
profile 0 15 65536 "Stock DFlash2"
