#!/bin/bash
# I-JEPA ResNet-50 pretraining on ImageNet-1k (all local GPUs). Extra args are passed to ijepa/train_ijepa.py.
#   scripts/pretrain.sh --data /dataset/imagenet/train --out logs/ijepa_r50 --epochs 100 --compile
set -euo pipefail
cd "$(dirname "$0")/.."
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
TRAIN_SCRIPT=${TRAIN_SCRIPT:-ijepa/train_ijepa.py}   # ijepa/train_ijepa_vit.py for ViT backbones
exec torchrun --standalone --nproc_per_node="$NGPU" "$TRAIN_SCRIPT" "$@"
