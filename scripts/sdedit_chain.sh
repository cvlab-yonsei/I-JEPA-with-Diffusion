#!/bin/bash
# d4 chain: regenerate every real ImageNet training image with LightningDiT (unconditional SDEdit, one process per GPU),
# then pretrain + evaluate d4 with the usual 40-epoch ViT-S screening.
#   setsid nohup scripts/sdedit_chain.sh >> logs/sdedit_chain.log 2>&1 < /dev/null &
# Env: WAIT_PID (start after this process exits), TSTAR, STEPS, CHUNK, OUT, VARIANTS (empty: generate only)
set -uo pipefail
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
TSTAR=${TSTAR:-0.35}
STEPS=${STEPS:-32}
CHUNK=${CHUNK:-500}
VARIANTS=${VARIANTS-"d4"}
OUT=${OUT:-data/sdedit_ldit}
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
  log "regenerate $NUM real images (t* $TSTAR, $STEPS-step grid, unconditional) -> $OUT ($(have)/$EXPECT chunks already done)"
  for r in $(seq 0 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES=$r python -m synth.sdedit_real --out $OUT --t-star $TSTAR --steps $STEPS --chunk $CHUNK \
      --rank $r --world $NGPU >> logs/sdedit_gen_r$r.log 2>&1 &
  done
  wait
fi
[ "$(have)" -eq "$EXPECT" ] || { log "FAILED: $OUT has $(have)/$EXPECT chunks (see logs/sdedit_gen_r*.log)"; exit 1; }
log "regeneration complete: $(have) chunks, $(du -sh $OUT | cut -f1)"
[ -n "$VARIANTS" ] && VARIANTS="$VARIANTS" scripts/sweep_variants.sh
log "=== sdedit chain finished ($OUT) ==="
