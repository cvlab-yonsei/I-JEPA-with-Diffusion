#!/bin/bash
# Usage: knn_when_ready.sh <ckpt> <out.json> [gpu]   — waits for the checkpoint, then runs kNN on that GPU.
set -uo pipefail
cd "$(dirname "$0")/.."
CKPT="$1"; OUT="$2"; GPU="${3:-0}"
until [ -f "$CKPT" ]; do sleep 60; done
sleep 30  # let the atomic rename settle and the writer finish the backbone_*.pth too
CUDA_VISIBLE_DEVICES=$GPU python3 eval/knn.py --arch "${ARCH:-resnet50}" --ckpt "$CKPT" --out "$OUT" --workers 8 --k 20 2>&1 | grep -E "^\[knn\]|Traceback|Error"
