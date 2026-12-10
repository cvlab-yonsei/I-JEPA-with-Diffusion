#!/bin/bash
# Perturbation-strength study on top of d4: regenerate the real images at t* 0.25 (stronger) and 0.5 (weaker), then
# d7 (curriculum 0.5 -> 0.35 -> 0.25), d5 (fixed 0.25), d6 (fixed 0.5). The t* 0.35 pool (data/sdedit_ldit) exists.
#   setsid nohup scripts/tstar_chain.sh >> logs/tstar_chain.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
log(){ echo "[$(date '+%F %T')] $*"; }
TSTAR=0.25 OUT=data/sdedit_ldit_t025 VARIANTS="" scripts/sdedit_chain.sh || { log "FAILED generation t* 0.25"; exit 1; }
TSTAR=0.5 OUT=data/sdedit_ldit_t050 VARIANTS="" scripts/sdedit_chain.sh || { log "FAILED generation t* 0.5"; exit 1; }
VARIANTS=${VARIANTS:-"d7 d5 d6"} scripts/sweep_variants.sh
log "=== t* chain finished ==="
