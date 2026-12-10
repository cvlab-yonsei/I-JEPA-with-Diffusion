#!/bin/bash
# Start scripts/long_chain.sh after a delay, once the GPUs are free of other jobs.
#   DELAY=25200 VARIANTS="d6 d8" setsid nohup scripts/delayed_chain.sh >> logs/long_chain.log 2>&1 < /dev/null &
# Env: DELAY (seconds), VARIANTS, FREE_MIN (minutes the GPUs must stay free before starting; guards against
# grabbing them in the gap between two stages of another job)
set -uo pipefail
cd "$(dirname "$0")/.."
DELAY=${DELAY:-25200}
FREE_MIN=${FREE_MIN:-10}
log(){ echo "[$(date '+%F %T')] $*"; }

log "delayed chain: sleeping ${DELAY}s, then VARIANTS=[${VARIANTS:-}]"
sleep "$DELAY"
free=0; busy_logged=0
while [ "$free" -lt "$FREE_MIN" ]; do
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
  if [ "$n" -eq 0 ]; then
    free=$((free + 1)); busy_logged=0
  else
    [ "$busy_logged" = 1 ] || log "GPUs busy ($n processes), waiting"
    busy_logged=1; free=0
  fi
  sleep 60
done
log "GPUs free for ${FREE_MIN} min, starting long chain"
VARIANTS="${VARIANTS:-d6 d8}" scripts/long_chain.sh
