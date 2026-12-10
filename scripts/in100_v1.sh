#!/bin/bash
# I-JEPA with the official masking / per-block prediction (variant v1) pretrained on the 100 IN-100 classes only,
# 1025 epochs (61 steps/epoch -> 62,525 steps ~= the IN-1k 100-epoch runs), evaluated like final_v1_vits.
#   setsid nohup scripts/in100_v1.sh >> logs/in100_v1.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
ARCH=vit_small_patch16_224
OUT=logs/in100_v1_vits; RES=results/in100_v1_vits
log(){ echo "[$(date '+%F %T')] $*"; }
mkdir -p "$RES"
if [ ! -f "$OUT/.done" ]; then
  log "pretrain v1 on IN-100 only, 1025 ep -> $OUT"
  torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:29711 \
    ijepa/train_jepa_v2.py --variant v1 --arch $ARCH --classes imagenet100_classes.json --out "$OUT" --epochs 1025 \
    --resume auto >> "$OUT.log" 2>&1 || { log "FAILED pretrain (see $OUT.log)"; exit 1; }
  log "pretrain done: $(grep -E '^ep .* done' "$OUT/train.log" | tail -1)"
fi
P=29712
for EV in "finetune:" "lowdata:--train-frac 0.1 --epochs 100 --eval-every 10"; do
  NAME="${EV%%:*}"; ARGS="${EV#*:}"; P=$((P + 1))
  [ -f "$RES/$NAME/result.json" ] && continue
  log "eval $NAME"
  torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:$P \
    eval/classify.py --arch $ARCH --mode finetune --ckpt "$OUT/last.pth" --out "$RES/$NAME" $ARGS > "$RES/$NAME.log" 2>&1 \
    && log "$NAME: $(python3 -c "import json;d=json.load(open('$RES/$NAME/result.json'));print(f\"top1 {d['final_top1']:.2f}\")")" \
    || log "FAILED $NAME (see $RES/$NAME.log)"
done
log "=== in100 v1 finished ==="
