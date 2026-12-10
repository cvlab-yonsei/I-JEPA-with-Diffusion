#!/bin/bash
# FT-evaluate Ours (final_d4_vits) at its 20-epoch checkpoint, then resume the IN-100 v1 run.
set -uo pipefail
cd "$(dirname "$0")/.."
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
RES=results/final_d4_vits; NAME=finetune_ep019
echo "[$(date '+%F %T')] eval $NAME"
torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:29731 \
  eval/classify.py --arch vit_small_patch16_224 --mode finetune --ckpt logs/final_d4_vits/backbone_ep019.pth \
  --out "$RES/$NAME" > "$RES/$NAME.log" 2>&1 \
  && echo "[$(date '+%F %T')] $NAME: $(python3 -c "import json;d=json.load(open('$RES/$NAME/result.json'));print(d['final_top1'])")" \
  || echo "[$(date '+%F %T')] FAILED $NAME"
echo "[$(date '+%F %T')] resume in100_v1"
exec scripts/in100_v1.sh >> logs/in100_v1.log 2>&1
