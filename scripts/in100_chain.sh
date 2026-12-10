#!/bin/bash
# I-JEPA ViT-S baseline (same recipe as logs/ijepa_vits) pretrained on the 100 IN-100 classes only (126,689 images),
# at two budgets: 100 epochs (same epochs as the IN-1k baseline, ~1/10 of its steps) and 1025 epochs (61 steps/epoch
# -> 62,525 steps ~= the baseline's 625 x 100 = 62,500; warmup kept at 15% of training). Evaluated like the baseline:
# IN-100 full fine-tune (50 ep) and the 10% stratified subset (100 ep).
#   WAIT_PID=<pid> setsid nohup scripts/in100_chain.sh >> logs/in100_chain.log 2>&1 < /dev/null &
# Outputs: logs/ijepa_vits_in100_ep<E>, results/ijepa_vits_in100_ep<E>/{finetune,lowdata}
set -uo pipefail
cd "$(dirname "$0")/.."
WAIT_PID=${WAIT_PID:-}
BUDGETS=${BUDGETS:-"100:15 1025:153.75"}   # epochs:warmup_epochs
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
ARCH=vit_small_patch16_224
PORT=29700
log(){ echo "[$(date '+%F %T')] $*"; }

if [ -n "$WAIT_PID" ]; then
  log "waiting for pid $WAIT_PID to finish"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
for B in $BUDGETS; do
  EP=${B%%:*}; WU=${B##*:}
  OUT=logs/ijepa_vits_in100_ep$EP; RES=results/ijepa_vits_in100_ep$EP
  mkdir -p "$RES"
  if [ ! -f "$OUT/.done" ]; then
    log "pretrain I-JEPA ViT-S on IN-100 only: $EP ep (warmup $WU ep) -> $OUT"
    PORT=$((PORT + 1))
    torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:$PORT \
      ijepa/train_ijepa_vit.py --arch $ARCH --data /dataset/imagenet/train --classes imagenet100_classes.json \
      --out "$OUT" --epochs "$EP" --warmup "$WU" --pred-depth 6 --pred-heads 6 --save-every 100000 --resume auto \
      >> "$OUT.log" 2>&1 || { log "FAILED pretrain ep$EP (see $OUT.log)"; continue; }
    log "pretrain ep$EP done: $(grep -E '^ep .* done' "$OUT/train.log" | tail -1)"
  fi
  for EV in "finetune:" "lowdata:--train-frac 0.1 --epochs 100 --eval-every 10"; do
    NAME="${EV%%:*}"; ARGS="${EV#*:}"
    [ -f "$RES/$NAME/result.json" ] && { log "skip ep$EP/$NAME"; continue; }
    log "eval ep$EP/$NAME"
    PORT=$((PORT + 1))
    torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:$PORT \
      eval/classify.py --arch $ARCH --mode finetune --ckpt "$OUT/last.pth" --out "$RES/$NAME" $ARGS \
      > "$RES/$NAME.log" 2>&1 \
      && log "ep$EP/$NAME: $(python3 -c "import json;d=json.load(open('$RES/$NAME/result.json'));print(f\"top1 {d['final_top1']:.2f} top5 {d['final_top5']:.2f}\")")" \
      || log "FAILED ep$EP/$NAME (see $RES/$NAME.log)"
  done
done
log "=== IN-100-only chain finished ==="
