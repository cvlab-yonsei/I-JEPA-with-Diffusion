#!/bin/bash
# d16: ablation on the number of regenerations per image. d4 uses one SDEdit regeneration (t* 0.35, noise seed 0,
# data/sdedit_ldit); this regenerates the same images with seeds 1..3 (synth/sdedit_real.py, one process per GPU) and
# screens d16_k2 (seeds 0-1) as soon as seed 1 is done, then d16_k4 (seeds 0-3). K = 1 is d4's own 40-epoch run.
#   setsid nohup scripts/regen_count_chain.sh >> logs/regen_count_chain.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
CHUNK=500
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
log(){ echo "[$(date '+%F %T')] $*"; }
NUM=$(python3 -c "import json,glob;print(len(json.load(open(glob.glob('logs/cache/*train_1000cls.json')[0]))['samples']))")
EXPECT=$(( (NUM + CHUNK - 1) / CHUNK ))

gen(){   # gen SEED: data/sdedit_ldit_s$SEED, same settings as data/sdedit_ldit except the noise seed
  local SEED=$1 OUT=data/sdedit_ldit_s$1
  have(){ ls $OUT/manifest/*.json 2>/dev/null | wc -l; }
  if [ "$(have)" -lt "$EXPECT" ]; then
    log "regenerate $NUM real images (t* 0.35, seed $SEED) -> $OUT ($(have)/$EXPECT chunks already done)"
    for r in $(seq 0 $((NGPU - 1))); do
      CUDA_VISIBLE_DEVICES=$r python -m synth.sdedit_real --out $OUT --t-star 0.35 --seed $SEED --chunk $CHUNK \
        --rank $r --world $NGPU >> logs/regen_s${SEED}_r$r.log 2>&1 &
    done
    wait
  fi
  [ "$(have)" -eq "$EXPECT" ] || { log "FAILED: $OUT has $(have)/$EXPECT chunks (see logs/regen_s${SEED}_r*.log)"; exit 1; }
  log "seed $SEED complete: $(have) chunks, $(du -sh $OUT | cut -f1)"
}

gen 1
VARIANTS=d16_k2 scripts/sweep_variants.sh
gen 2
gen 3
VARIANTS=d16_k4 scripts/sweep_variants.sh
log "=== regeneration-count chain finished ==="
