#!/bin/bash
# d8 (all versions of each image as contexts for the same real-image targets) and d9 (d4 + block-level InfoNCE with
# in-batch negatives) at the 40-epoch screening budget, after the running 100-ep d4 job; then 100-ep runs of LONG.
#   WAIT_PID=<pid> setsid nohup scripts/mv_chain.sh >> logs/mv_chain.log 2>&1 < /dev/null &
# Env: WAIT_PID, VARIANTS (40 ep, default "d8 d9"), LONG (100 ep afterwards, default "d6"; empty: none)
set -uo pipefail
cd "$(dirname "$0")/.."
log(){ echo "[$(date '+%F %T')] $*"; }
if [ -n "${WAIT_PID:-}" ]; then
  log "waiting for pid $WAIT_PID to finish"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
fi
VARIANTS=${VARIANTS:-"d8 d9"} scripts/sweep_variants.sh
LONG=${LONG-"d6"}
[ -n "$LONG" ] && VARIANTS="$LONG" scripts/long_chain.sh
log "=== mv chain finished ==="
