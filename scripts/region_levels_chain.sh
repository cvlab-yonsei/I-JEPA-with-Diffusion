#!/bin/bash
# d10 at stronger target-only perturbation: t* 0.25 (d10_t025), then t* 0 = target blocks redrawn from pure noise (d10_t000).
#   setsid nohup scripts/region_levels_chain.sh >> logs/region_chain.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
TSTAR=0.25 OUT=data/sdedit_region_t025 VARIANTS=d10_t025 scripts/region_chain.sh
TSTAR=0.0 OUT=data/sdedit_region_t000 VARIANTS=d10_t000 scripts/region_chain.sh
echo "[$(date '+%F %T')] === region levels chain finished ==="
