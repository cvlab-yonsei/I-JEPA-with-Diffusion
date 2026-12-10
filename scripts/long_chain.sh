#!/bin/bash
# 100-epoch ViT-S runs of the SDEdit-pair variants (d4: t*=0.35, d6: t*=0.5), evaluated like final_v1_vits
# (IN-100 full fine-tune + 10% low-data) so they compare directly with I-JEPA 89.2/75.8 and v1 90.1/78.1.
#   setsid nohup scripts/long_chain.sh >> logs/long_chain.log 2>&1 < /dev/null &
# Outputs: logs/final_<V>_vits, results/final_<V>_vits/{finetune,lowdata}
set -uo pipefail
cd "$(dirname "$0")/.."
for V in ${VARIANTS:-d4 d6}; do
  VARIANT=$V EPOCHS=${EPOCHS:-100} ARCHS="vits:vit_small_patch16_224" TAG=final AGG=0 scripts/final_variant.sh
done
echo "[$(date '+%F %T')] === long chain finished ==="
