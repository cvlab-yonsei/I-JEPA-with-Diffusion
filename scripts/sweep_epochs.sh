#!/bin/bash
# Downstream (full fine-tuning) performance vs. pretraining epoch, for all backbones.
#   Protocol A: IN-100 full train set, 50-ep fine-tune          -> results/<run>/finetune_ep<NNN>/
#   Protocol B: IN-100 10% train subset (stratified), 100 ep    -> results/<run>/lowdata_ep<NNN>/, lowdata_scratch/
# Runs sequentially on all GPUs, skips finished runs, continues on failure. Detached:
#   setsid nohup scripts/sweep_epochs.sh > logs/sweep_epochs.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
CKPTS=${CKPTS:-"000 002 009 019 039 059 079 099"}
RUNS=${RUNS:-"ijepa_r50:resnet50 ijepa_vits:vit_small_patch16_224 ijepa_vitb:vit_base_patch16_224"}
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
PORT=29520
log(){ echo "[$(date '+%F %T')] $*"; }

run_ft(){  # run_ft <arch> <out_dir> <classify.py args...>
  local arch="$1" out="$2"; shift 2
  [ -f "$out/result.json" ] && { log "skip $out (done)"; return 0; }
  log "run  $out"
  PORT=$((PORT + 1))
  torchrun --nnodes=1 --nproc_per_node="$NGPU" --rdzv_backend=c10d --rdzv_endpoint=localhost:$PORT \
    eval/classify.py --arch "$arch" --out "$out" "$@" > "$out.log" 2>&1 \
    && log "done $out: $(python3 -c "import json;d=json.load(open('$out/result.json'));print(f\"top1 {d['final_top1']:.2f} top5 {d['final_top5']:.2f}\")")" \
    || log "FAILED $out (see $out.log)"
}

scratch_lr(){ case "$1" in vit*) echo "--lr 2.5e-4" ;; *) echo "" ;; esac; }  # stable from-scratch lr for ViT (peak 5e-4 @ bs 512)

log "=== sweep start: runs=[$RUNS] ckpts=[$CKPTS] ==="
# ---- Protocol B first (cheap): 10% data, 100 epochs ----
for R in $RUNS; do
  run="${R%%:*}"; arch="${R##*:}"
  run_ft "$arch" "results/$run/lowdata_scratch" --mode scratch $(scratch_lr "$arch") --train-frac 0.1 --epochs 100 --eval-every 10
  for e in $CKPTS; do
    run_ft "$arch" "results/$run/lowdata_ep$e" --mode finetune --ckpt "logs/$run/ep$e.pth" --train-frac 0.1 --epochs 100 --eval-every 10
  done
done
# ---- Protocol A: full data, 50 epochs (final checkpoint 'finetune/' and 'scratch*/' already exist) ----
for R in $RUNS; do
  run="${R%%:*}"; arch="${R##*:}"
  for e in $CKPTS; do
    [ "$e" = "099" ] && [ -f "results/$run/finetune/result.json" ] && { log "skip results/$run/finetune_ep099 (= finetune/)"; continue; }
    run_ft "$arch" "results/$run/finetune_ep$e" --mode finetune --ckpt "logs/$run/ep$e.pth"
  done
done
log "=== sweep finished ==="
python3 scripts/aggregate_epochs.py || true
