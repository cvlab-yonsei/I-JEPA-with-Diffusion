#!/bin/bash
# LightningDiT synthetic-data chain: generate the sibling-pair pool (one process per GPU), then pretrain + evaluate
# the d-variants with the usual 40-epoch ViT-S screening.
#   setsid nohup scripts/synth_chain.sh >> logs/synth_chain.log 2>&1 < /dev/null &
# Env: NUM (pool size), STEPS (Euler steps), TSTAR (sibling re-noise time), VARIANTS
set -uo pipefail
cd "$(dirname "$0")/.."
NUM=${NUM:-640000}
STEPS=${STEPS:-64}
TSTAR=${TSTAR:-0.5}
CHUNK=${CHUNK:-250}
VARIANTS=${VARIANTS:-"d1 d2 d3"}
POOL=data/synth_ldit
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
log(){ echo "[$(date '+%F %T')] $*"; }

EXPECT=$(( (NUM + CHUNK - 1) / CHUNK ))
have(){ ls $POOL/manifest/*.json 2>/dev/null | wc -l; }
if [ "$(have)" -lt "$EXPECT" ]; then
  log "generate $NUM sibling pairs (steps $STEPS, t* $TSTAR) -> $POOL ($(have)/$EXPECT chunks already done)"
  mkdir -p logs
  for r in $(seq 0 $((NGPU - 1))); do
    CUDA_VISIBLE_DEVICES=$r python -m synth.generate --out $POOL --num $NUM --steps $STEPS --t-star $TSTAR \
      --chunk $CHUNK --rank $r --world $NGPU >> logs/synth_gen_r$r.log 2>&1 &
  done
  wait
fi
[ "$(have)" -eq "$EXPECT" ] || { log "FAILED: pool has $(have)/$EXPECT chunks (see logs/synth_gen_r*.log)"; exit 1; }
log "pool complete: $(have) chunks, $(du -sh $POOL | cut -f1)"
VARIANTS="$VARIANTS" scripts/sweep_variants.sh
log "=== synth chain finished ==="
