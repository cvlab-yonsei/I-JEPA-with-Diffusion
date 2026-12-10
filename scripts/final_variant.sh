#!/bin/bash
# Run the winning JEPA variant at the full 100-epoch budget and evaluate it, ViT-S first then ViT-B.
#   VARIANT=v1 setsid nohup scripts/final_variant.sh > logs/final_variant.log 2>&1 &
# Env: VARIANT, EPOCHS, ARCHS ("short:arch ..."), TAG, AGG (0: do not rewrite results/final_comparison.md)
set -uo pipefail
cd "$(dirname "$0")/.."
VARIANT=${VARIANT:-v1}
EPOCHS=${EPOCHS:-100}
ARCHS=${ARCHS:-"vits:vit_small_patch16_224 vitb:vit_base_patch16_224"}
TAG=${TAG:-final}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
PORT=29600
log(){ echo "[$(date '+%F %T')] $*"; }

log "=== final runs: variant=$VARIANT epochs=$EPOCHS archs=[$ARCHS] ==="
for A in $ARCHS; do
  SHORT="${A%%:*}"; ARCH="${A##*:}"
  OUT=logs/${TAG}_${VARIANT}_${SHORT}; RES=results/${TAG}_${VARIANT}_${SHORT}
  mkdir -p "$RES"
  # ViT-B uses the deeper predictor of the earlier ViT-B baseline so the comparison isolates the method change
  case "$SHORT" in vitb) PRED="--pred-depth 12 --pred-heads 12" ;; *) PRED="" ;; esac
  if [ ! -f "$OUT/.done" ]; then
    log "pretrain $VARIANT on $ARCH ($EPOCHS ep) -> $OUT"
    PORT=$((PORT + 1))
    torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:$PORT \
      ijepa/train_jepa_v2.py --variant "$VARIANT" --arch "$ARCH" --out "$OUT" --epochs "$EPOCHS" --resume auto $PRED \
      >> "$OUT.log" 2>&1 || { log "FAILED pretrain $SHORT (see $OUT.log)"; continue; }
    log "pretrain $SHORT done: $(grep -E '^ep .* done' "$OUT/train.log" | tail -1)"
  else
    log "skip pretrain $SHORT (done)"
  fi
  for EV in "finetune:--save-best" "lowdata:--train-frac 0.1 --epochs 100 --eval-every 10"; do
    NAME="${EV%%:*}"; ARGS="${EV#*:}"
    [ -f "$RES/$NAME/result.json" ] && { log "skip $SHORT/$NAME"; continue; }
    log "eval $SHORT/$NAME"
    PORT=$((PORT + 1))
    torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:$PORT \
      eval/classify.py --arch "$ARCH" --mode finetune --ckpt "$OUT/last.pth" --out "$RES/$NAME" $ARGS \
      > "$RES/$NAME.log" 2>&1 \
      && log "$SHORT/$NAME: $(python3 -c "import json;d=json.load(open('$RES/$NAME/result.json'));print(f\"top1 {d['final_top1']:.2f} top5 {d['final_top5']:.2f}\")")" \
      || log "FAILED $SHORT/$NAME (see $RES/$NAME.log)"
  done
  # fully trained and evaluated: drop the ~0.6-2 GB resume checkpoint, backbone_last.pth stays
  [ -f "$OUT/.done" ] && [ -f "$RES/finetune/result.json" ] && [ -f "$RES/lowdata/result.json" ] && rm -f "$OUT/last.pth"
done
log "=== final runs finished ==="
[ "${AGG:-1}" = 1 ] && { python3 scripts/aggregate_final.py || true; }
