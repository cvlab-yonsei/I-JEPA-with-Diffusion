#!/bin/bash
# Full pipeline: wait for ImageNet -> I-JEPA ResNet-50 pretraining on IN-1k -> ImageNet-100 evaluation.
# Detached run:  setsid nohup scripts/run_pipeline.sh > logs/pipeline.log 2>&1 &
# Env: EPOCHS (default 100), OUT (logs/ijepa_r50), RESULTS (results/ijepa_r50), PRETRAIN_ARGS, SCRATCH (1),
#      ARCH (resnet50 | vit_base_patch16_224 | vit_small_patch16_224 ...) -> picks the ViT trainer for vit_* archs
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-100}
OUT=${OUT:-logs/ijepa_r50}
RESULTS=${RESULTS:-results/ijepa_r50}
PRETRAIN_ARGS=${PRETRAIN_ARGS:-}
export ARCH=${ARCH:-resnet50}
case "$ARCH" in vit*) export TRAIN_SCRIPT=ijepa/train_ijepa_vit.py ;; *) export TRAIN_SCRIPT=ijepa/train_ijepa.py ;; esac
mkdir -p logs "$RESULTS"
log(){ echo "[$(date '+%F %T')] $*"; }

log "=== pipeline start (ARCH=$ARCH EPOCHS=$EPOCHS OUT=$OUT RESULTS=$RESULTS TRAIN_SCRIPT=$TRAIN_SCRIPT) ==="
until [ -f /dataset/imagenet/.all.done ]; do sleep 60; done
N=$(find /dataset/imagenet/train -type f | wc -l)
log "ImageNet ready: train images $N"
[ "$N" -ge 1281167 ] || { log "train set incomplete ($N < 1281167)"; exit 1; }

# reference: kNN with a random-init backbone (what 'no learning' looks like)
export PROTOCOLS=${PROTOCOLS:-"knn linear finetune scratch"}   # evaluation protocols for scripts/eval_all.sh
KNN_CHECKS=0; case " $PROTOCOLS " in *" knn "*) KNN_CHECKS=1 ;; esac

# reference: kNN with a random-init backbone (what 'no learning' looks like) — only when kNN is among the protocols
[ "$KNN_CHECKS" = 0 ] || [ -f "$RESULTS/knn_random.json" ] || CUDA_VISIBLE_DEVICES=0 python3 eval/knn.py --arch "$ARCH" --ckpt random --out "$RESULTS/knn_random.json" --workers 16

if [ ! -f "$OUT/.done" ]; then
  # early collapse check on the epoch-3 checkpoint, run alongside training on GPU 0
  [ "$KNN_CHECKS" = 0 ] || ( until [ -f "$OUT/ep002.pth" ] || [ -f "$OUT/.done" ]; do sleep 120; done
    [ -f "$OUT/ep002.pth" ] && [ ! -f "$RESULTS/knn_ep002.json" ] && CUDA_VISIBLE_DEVICES=0 python3 eval/knn.py --arch "$ARCH" --ckpt "$OUT/ep002.pth" --out "$RESULTS/knn_ep002.json" --workers 8 --k 20 \
      > "$RESULTS/knn_ep002.log" 2>&1 || true ) &
  log "pretraining: $EPOCHS epochs -> $OUT"
  scripts/pretrain.sh --arch "$ARCH" --data /dataset/imagenet/train --out "$OUT" --epochs "$EPOCHS" --resume auto $PRETRAIN_ARGS
  wait
fi

log "evaluation -> $RESULTS"
scripts/eval_all.sh "$OUT/last.pth" "$RESULTS"
touch "$RESULTS/.done"
log "=== pipeline finished ==="
