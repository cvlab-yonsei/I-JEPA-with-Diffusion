#!/bin/bash
# Noise controls for the GRPO variants, inserted between g4 and the n-series.
#   setsid nohup scripts/grpo_controls.sh >> logs/grpo_controls.log 2>&1 &
# g1/g2/g3 all landed at ~69.4 on the 10% protocol vs 71.0 for w5, regardless of strength or group scope.
# Before reading that as an effect of the weighting, measure how much of it is noise:
#   1. fine-tune seed noise: re-run the 10% protocol with seeds 1 and 2 on w5 and g1-g4 (same backbones, same subset)
#   2. pretraining seed noise: pretrain w5 again with --seed 1 and evaluate it the same way
# then resume the paused queue.
set -uo pipefail
cd "$(dirname "$0")/.."
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
ARCH=vit_small_patch16_224
PORT=29660
log(){ echo "[$(date '+%F %T')] $*"; }

# --- hand over from the running sweep (g4 in progress) at an epoch boundary; checkpoints are written atomically
if pgrep -f "scripts/sweep_variants.sh" > /dev/null; then
  if [ -f logs/jepa_v2_g4/train.log ] && [ ! -f logs/jepa_v2_g4/.done ]; then
    n0=$(grep -c "done in" logs/jepa_v2_g4/train.log)
    log "waiting for the current g4 epoch to finish (done so far: $n0)"
    while [ "$(grep -c 'done in' logs/jepa_v2_g4/train.log)" -le "$n0" ] && [ ! -f logs/jepa_v2_g4/.done ]; do sleep 5; done
    sleep 20
  fi
  log "stopping the running sweep"
  pkill -f "scripts/sweep_variants.sh"; sleep 2; pkill -f "ijepa/train_jepa_v2.py"; pkill -f "eval/classify.py"
  while pgrep -f "ijepa/train_jepa_v2.py|eval/classify.py" > /dev/null; do sleep 5; done
  sleep 10
fi

# --- finish g4 (resumes from last.pth) with the normal sweep
VARIANTS="g4" scripts/sweep_variants.sh

# --- 1. fine-tune seed noise on the 10% protocol
lowdata(){  # $1 backbone ckpt, $2 out dir, $3 seed
  [ -f "$2/result.json" ] && { log "skip $2"; return; }
  PORT=$((PORT + 1))
  torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:$PORT \
    eval/classify.py --arch "$ARCH" --mode finetune --ckpt "$1" --out "$2" \
    --train-frac 0.1 --epochs 100 --eval-every 10 --seed "$3" > "$2.log" 2>&1 \
    && log "$2: $(python3 -c "import json;d=json.load(open('$2/result.json'));print(f\"top1 {d['final_top1']:.2f}\")")" \
    || log "FAILED $2 (see $2.log)"
}
for S in 1 2; do
  for V in w5 g1 g2 g3 g4; do
    lowdata logs/jepa_v2_$V/backbone_last.pth results/jepa_v2_$V/lowdata_s$S $S
  done
done

# --- 2. pretraining seed noise: w5 with --seed 1 (outputs logs/jepa_v2_s1_w5, results/jepa_v2_s1_w5)
VARIANTS="w5" TAG=jepa_v2_s1 EXTRA="--seed 1" scripts/sweep_variants.sh
for S in 1 2; do
  lowdata logs/jepa_v2_s1_w5/backbone_last.pth results/jepa_v2_s1_w5/lowdata_s$S $S
done
log "=== GRPO controls finished ==="
python3 scripts/aggregate_grpo.py || true

# --- resume the paused queue
VARIANTS="n1 n2 n3 n4 n5 x3" scripts/sweep_variants.sh
