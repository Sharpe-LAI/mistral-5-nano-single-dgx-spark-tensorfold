#!/usr/bin/env bash
# Restarts the service. Run only on a dedicated, idle Spark.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/measure-profile.sh
export GB10_PHASE3=0 TF_NEMOCHONK_TC_GDP=0 TF_NEMOCHONK_TC_MOE=0
export GB10_PHASE2=0 DRAFTS=dflash2 FOREGROUND=0 TF_NEMOCHONK_SHORTLIST=1

for flag in TF_NEMOCHONK_{SPARSE_W2,DECODE_OVERLAP,MX8_GDP,MX8_TRUNK,MX8_HEAD}; do export "$flag=0"; done

profile() (
  export DF2_TUNE="$1" TF_NEMOCHONK_DF2_MAX_NODES="$2" TF_NEMOCHONK_DF2_SHORTLIST_VOCAB="$3"
  measure_profile "$4"
)

# Build before interrupting the existing service.
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  DF2_TUNE=1 ./scripts/prepare.sh --image-only
fi
profile 1 15 32768 "Shortlist 32K, 15 nodes"
profile 1 3 32768 "Shortlist 32K, 3 nodes"
profile 1 3 65536 "Shortlist 64K, 3 nodes"
profile 0 15 65536 "Stock DFlash2"
