#!/bin/bash
# ViT experiments chain: ViT-B/16 (official I-JEPA config) then ViT-S/16 (param-matched to ResNet-50).
#   setsid nohup scripts/run_vit_chain.sh > logs/pipeline_vit.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-100}
export PROTOCOLS=${PROTOCOLS:-"finetune scratch"}   # user request (2026-09-22): evaluate with full fine-tuning, not kNN / linear probe
ARCH=vit_base_patch16_224  OUT=logs/ijepa_vitb RESULTS=results/ijepa_vitb EPOCHS=$EPOCHS scripts/run_pipeline.sh
ARCH=vit_small_patch16_224 OUT=logs/ijepa_vits RESULTS=results/ijepa_vits EPOCHS=$EPOCHS PRETRAIN_ARGS="--pred-depth 6 --pred-heads 6" scripts/run_pipeline.sh
echo "[$(date '+%F %T')] === ViT chain finished ==="
