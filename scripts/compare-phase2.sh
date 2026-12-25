#!/usr/bin/env bash
# Restarts a dedicated Spark for each profile. Run without other traffic.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/measure-profile.sh
export GB10_PHASE3=0 TF_NEMOCHONK_TC_GDP=0 TF_NEMOCHONK_TC_MOE=0
export DF2_TUNE=0 FOREGROUND=0 DRAFTS="${DRAFTS:-dflash2}" PARALLEL=1
case "$DRAFTS" in mtp|dflash2) ;; *) echo "Use DRAFTS=mtp or dflash2" >&2; exit 2 ;; esac
case "${1:-}" in ""|--mx8) ;; *) echo "Usage: $0 [--mx8]" >&2; exit 2 ;; esac

phase2_profile() (
  export GB10_PHASE2="$1" TF_NEMOCHONK_SPARSE_W2="$2" TF_NEMOCHONK_DECODE_OVERLAP="$3"
  export TF_NEMOCHONK_MX8_GDP="$4" TF_NEMOCHONK_MX8_TRUNK="$5" TF_NEMOCHONK_MX8_HEAD="$6"
  measure_profile "$DRAFTS · $7"
)

if [[ "${DRY_RUN:-0}" != 1 ]]; then
  GB10_PHASE2=1 ./scripts/prepare.sh --image-only
fi
phase2_profile 1 0 0 0 0 0 "Phase 2 control"
phase2_profile 1 1 0 0 0 0 "Sparse W2"
phase2_profile 1 0 1 0 0 0 "Decode overlap"
phase2_profile 1 1 1 0 0 0 "Sparse W2 + overlap"
if [[ "${1:-}" == --mx8 ]]; then
  phase2_profile 1 0 0 1 0 0 "MXFP8 GDP"
  phase2_profile 1 0 0 0 1 0 "MXFP8 trunk"
  phase2_profile 1 0 0 0 0 1 "MXFP8 head"
  phase2_profile 1 1 1 1 1 1 "All phase 2 options"
fi
phase2_profile 0 0 0 0 0 0 "Stock"
