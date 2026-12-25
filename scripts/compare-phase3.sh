#!/usr/bin/env bash
# Five restarts. Run on a dedicated, idle Spark. Keep errors in the same log.
set -euo pipefail
cd "$(dirname "$0")/.."
exec 2>&1
source scripts/measure-profile.sh
export FOREGROUND=0 PREPARE=auto PARALLEL=1 DF2_TUNE=0 DRAFTS="${DRAFTS:-dflash2}"
export TF_NEMOCHONK_SPARSE_W2=0 TF_NEMOCHONK_DECODE_OVERLAP=0
export TF_NEMOCHONK_MX8_TRUNK=0 TF_NEMOCHONK_MX8_HEAD=0
case "$DRAFTS" in mtp|dflash2) ;; *) echo "Use DRAFTS=mtp or dflash2"; exit 2 ;; esac

# Build once and check numerical results on the actual GPU before stopping the server.
(
  export GB10_PHASE3=1
  source scripts/config.sh
  if [[ "$DRY_RUN" != 1 ]]; then
    ./scripts/prepare.sh --image-only
    docker run --rm --gpus all --entrypoint /opt/tensorfold/native/bin/check-phase3 "$IMAGE"
  fi
)

failed=0
profile() {
  local name="$5" rc
  echo "Testing $name"
  set +e
  (
    set -e
    export GB10_PHASE3="$1" GB10_PHASE2="$1" TF_NEMOCHONK_MX8_GDP="$2"
    export TF_NEMOCHONK_TC_GDP="$3" TF_NEMOCHONK_TC_MOE="$4"
    measure_profile "$DRAFTS · $name"
  )
  rc=$?
  set -e
  if ((rc)); then
    echo "FAIL $name (exit $rc). Skipping this result."
    failed=1
  fi
}

profile 1 1 0 0 "GDP MXFP8 weights only"
profile 1 1 1 0 "GDP Tensor Cores"
profile 1 0 0 1 "MoE Tensor Cores"
profile 1 1 1 1 "GDP + MoE Tensor Cores"
profile 0 0 0 0 "Stock"
exit "$failed"
