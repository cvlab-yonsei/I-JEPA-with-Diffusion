#!/bin/bash
# Usage: finetune_when_ready.sh <ckpt> <out_dir> [arch] [port] — waits for the checkpoint, then runs a full IN-100 fine-tune.
set -uo pipefail
cd "$(dirname "$0")/.."
CKPT="$1"; OUT="$2"; ARCH="${3:-resnet50}"; PORT="${4:-29512}"
until [ -f "$CKPT" ]; do sleep 60; done
sleep 30
torchrun --nnodes=1 --nproc_per_node=4 --rdzv_backend=c10d --rdzv_endpoint=localhost:$PORT eval/classify.py --arch "$ARCH" --mode finetune --ckpt "$CKPT" --out "$OUT" 2>&1 | grep -E "^\[(finetune|eval|result)\]|Traceback|Error"
