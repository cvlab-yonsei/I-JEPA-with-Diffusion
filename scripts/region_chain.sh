#!/bin/bash
# d10 chain: regenerate only the JEPA target blocks of every real ImageNet training image (synth/sdedit_region.py,
# t* 0.35, one process per GPU), then the 40-epoch ViT-S screening of d10 (target-only regeneration) and d10c (its
# control: same pairs / plans / direction with d4's whole-image regenerations).
#   setsid nohup scripts/region_chain.sh >> logs/region_chain.log 2>&1 < /dev/null &
# Env: WAIT_PID (start after this process exits), TSTAR, OUT, VARIANTS, GEN_ARGS (e.g. --invert for d11)
set -uo pipefail
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
TSTAR=${TSTAR:-0.35}
CHUNK=500
OUT=${OUT:-data/sdedit_region_t035}
VARIANTS=${VARIANTS-"d10 d10c"}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
log(){ echo "[$(date '+%F %T')] $*"; }

if [ -n "$WAIT_PID" ]; then
  log "waiting for pid $WAIT_PID to finish"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
fi
NUM=$(python3 -c "import json,glob;print(len(json.load(open(glob.glob('logs/cache/*train_1000cls.json')[0]))['samples']))")
EXPECT=$(( (NUM + CHUNK - 1) / CHUNK ))
have(){ ls $OUT/manifest/*.json 2>/dev/null | wc -l; }
if [ "$(have)" -lt "$EXPECT" ]; then
  log "regenerate target blocks of $NUM real images (t* $TSTAR) -> $OUT ($(have)/$EXPECT chunks already done)"
  for r in $(seq 0 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES=$r python -m synth.sdedit_region --out $OUT --t-star $TSTAR --chunk $CHUNK ${GEN_ARGS:-} \
      --rank $r --world $NGPU >> logs/region_gen_r$r.log 2>&1 &
  done
  wait
fi
[ "$(have)" -eq "$EXPECT" ] || { log "FAILED: $OUT has $(have)/$EXPECT chunks (see logs/region_gen_r*.log)"; exit 1; }
log "regeneration complete: $(have) chunks, $(du -sh $OUT | cut -f1)"
[ -n "$VARIANTS" ] && VARIANTS="$VARIANTS" scripts/sweep_variants.sh
log "=== region chain finished ==="
