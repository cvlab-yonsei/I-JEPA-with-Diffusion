#!/bin/bash
# JEPA method variants, screened at a fixed pretraining budget on ViT-S/16, then evaluated by full fine-tuning.
#   setsid nohup scripts/sweep_variants.sh > logs/sweep_variants.log 2>&1 &
# Env: VARIANTS, EPOCHS (pretraining budget), ARCH, TAG (output prefix)
set -uo pipefail
cd "$(dirname "$0")/.."
VARIANTS=${VARIANTS:-"baseline v1 v2 v3 v4"}
EPOCHS=${EPOCHS:-40}
ARCH=${ARCH:-vit_small_patch16_224}
TAG=${TAG:-jepa_v2}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
EXTRA=${EXTRA:-}
PORT=29560
log(){ echo "[$(date '+%F %T')] $*"; }

for V in $VARIANTS; do
  OUT=logs/${TAG}_${V}; RES=results/${TAG}_${V}
  mkdir -p "$RES"
  if [ ! -f "$OUT/.done" ]; then
    log "pretrain $V ($EPOCHS ep, $ARCH) -> $OUT"
    PORT=$((PORT + 1))
    torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:$PORT \
      ijepa/train_jepa_v2.py --variant "$V" --arch "$ARCH" --out "$OUT" --epochs "$EPOCHS" --resume auto $EXTRA \
      >> "$OUT.log" 2>&1 || { log "FAILED pretrain $V (see $OUT.log)"; continue; }
    log "pretrain $V done: $(grep -E '^ep .* done' "$OUT/train.log" | tail -1)"
  else
    log "skip pretrain $V (done)"
  fi
  for EV in "finetune:" "lowdata:--train-frac 0.1 --epochs 100 --eval-every 10"; do
    NAME="${EV%%:*}"; ARGS="${EV#*:}"
    [ -f "$RES/$NAME/result.json" ] && { log "skip $V/$NAME"; continue; }
    log "eval $V/$NAME"
    PORT=$((PORT + 1))
    torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:$PORT \
      eval/classify.py --arch "$ARCH" --mode finetune --ckpt "$OUT/last.pth" --out "$RES/$NAME" $ARGS \
      > "$RES/$NAME.log" 2>&1 \
      && log "$V/$NAME: $(python3 -c "import json;d=json.load(open('$RES/$NAME/result.json'));print(f\"top1 {d['final_top1']:.2f} top5 {d['final_top5']:.2f}\")")" \
      || log "FAILED $V/$NAME (see $RES/$NAME.log)"
  done
  # fully trained and evaluated: drop the ~0.6-2 GB resume checkpoint, backbone_last.pth stays
  [ -f "$OUT/.done" ] && [ -f "$RES/finetune/result.json" ] && [ -f "$RES/lowdata/result.json" ] && rm -f "$OUT/last.pth"
done
log "=== variant sweep finished ==="
python3 scripts/aggregate_variants.py || true
