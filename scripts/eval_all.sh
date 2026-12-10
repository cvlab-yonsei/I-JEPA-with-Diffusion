#!/bin/bash
# ImageNet-100 evaluation of an I-JEPA checkpoint: kNN -> linear probe -> fine-tune (-> scratch baseline).
#   scripts/eval_all.sh logs/ijepa_r50/last.pth results/ijepa_r50
# Env: NGPU (default all), SCRATCH=0 to skip the random-init baseline, EXTRA="..." passed to classify.py
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT="$1"; OUT="${2:-results}"
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
ARCH=${ARCH:-resnet50}
EXTRA=${EXTRA:-}
PROTOCOLS=${PROTOCOLS:-"knn linear finetune scratch"}   # subset/order of: knn linear finetune scratch
[ "${SCRATCH:-1}" = "1" ] || PROTOCOLS=${PROTOCOLS// scratch/}
mkdir -p "$OUT"
log(){ echo "[$(date '+%F %T')] $*"; }
run(){ torchrun --standalone --nproc_per_node="$NGPU" eval/classify.py --arch "$ARCH" $EXTRA "$@"; }

for P in $PROTOCOLS; do
  case "$P" in
    knn)      [ -f "$OUT/knn.json" ]             || { log "kNN";             python3 eval/knn.py --arch "$ARCH" --ckpt "$CKPT" --out "$OUT/knn.json"; } ;;
    linear)   [ -f "$OUT/linear/result.json" ]   || { log "linear probe";    run --mode linear   --ckpt "$CKPT" --out "$OUT/linear"; } ;;
    finetune) [ -f "$OUT/finetune/result.json" ] || { log "fine-tune";       run --mode finetune --save-best --ckpt "$CKPT" --out "$OUT/finetune"; } ;;
    scratch)  [ -f "$OUT/scratch/result.json" ]  || { log "scratch baseline"; run --mode scratch --out "$OUT/scratch"; } ;;
  esac
done

log "summary -> $OUT/summary.md"
python3 - "$OUT" "$CKPT" <<'PY'
import json, os, sys
out, ckpt = sys.argv[1], sys.argv[2]
def load(p):
    p = os.path.join(out, p); return json.load(open(p)) if os.path.exists(p) else None
knn, lin, ft, sc = load("knn.json"), load("linear/result.json"), load("finetune/result.json"), load("scratch/result.json")
knn_rand = load("knn_random.json")
L = [f"# ImageNet-100 evaluation\n", f"checkpoint: `{ckpt}`\n", "| protocol | top-1 | top-5 | note |", "|---|---|---|---|"]
if knn_rand: L.append(f"| kNN k=20 (random-init backbone) | {knn_rand['knn20_top1']:.2f} | {knn_rand['knn20_top5']:.2f} | reference |")
if knn:
    for k in (10, 20, 100):
        if f"knn{k}_top1" in knn: L.append(f"| kNN k={k} (frozen I-JEPA backbone) | {knn[f'knn{k}_top1']:.2f} | {knn[f'knn{k}_top5']:.2f} | center-crop features |")
if lin: L.append(f"| linear probe (frozen) | {lin['final_top1']:.2f} | {lin['final_top5']:.2f} | {lin['epochs']} ep, best {lin['best_top1']:.2f} @ep{lin['best_epoch']} |")
import glob, re
for p in sorted(glob.glob(os.path.join(out, "finetune_ep*/result.json"))):  # intermediate pretraining checkpoints
    d = json.load(open(p)); ep = int(re.search(r"finetune_ep(\d+)", p).group(1)) + 1
    L.append(f"| fine-tune (I-JEPA init, pretrain epoch {ep}) | {d['final_top1']:.2f} | {d['final_top5']:.2f} | {d['epochs']} ep, best {d['best_top1']:.2f} @ep{d['best_epoch']} |")
if ft:  L.append(f"| fine-tune (I-JEPA init, final) | {ft['final_top1']:.2f} | {ft['final_top5']:.2f} | {ft['epochs']} ep, best {ft['best_top1']:.2f} @ep{ft['best_epoch']} |")
if sc:  L.append(f"| fine-tune (random init, same recipe) | {sc['final_top1']:.2f} | {sc['final_top5']:.2f} | {sc['epochs']} ep, best {sc['best_top1']:.2f} @ep{sc['best_epoch']} |")
for p in sorted(glob.glob(os.path.join(out, "scratch_*/result.json"))):  # extra scratch baselines (e.g. other lr)
    d = json.load(open(p)); tag = os.path.basename(os.path.dirname(p))[len("scratch_"):]
    L.append(f"| fine-tune (random init, {tag}) | {d['final_top1']:.2f} | {d['final_top5']:.2f} | {d['epochs']} ep, peak lr {d['peak_lr']:.2g}, best {d['best_top1']:.2f} @ep{d['best_epoch']} |")
open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
PY
