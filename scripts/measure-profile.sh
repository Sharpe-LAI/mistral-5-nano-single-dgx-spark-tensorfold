# shellcheck shell=bash
# Run each profile in a subshell so configuration cannot leak between images.
measure_profile() (
  echo "## $1"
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
  python3 tools/rounds.py --url "$url" --model "$SERVED_NAME" --label "$1" \
    --no-thinking --runs "${RUNS:-5}" --max-tokens 256 --mtp on
)
