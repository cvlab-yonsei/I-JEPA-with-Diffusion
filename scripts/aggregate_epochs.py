#!/usr/bin/env python3
"""Aggregate downstream accuracy vs. pretraining epoch into results/epoch_sweep.md and results/epoch_sweep.json."""
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("ResNet-50", "ijepa_r50"), ("ViT-S/16", "ijepa_vits"), ("ViT-B/16", "ijepa_vitb")]
CKPT_EPOCHS = {"000": 1, "002": 3, "009": 10, "019": 20, "029": 30, "039": 40, "049": 50, "059": 60, "069": 70, "079": 80, "089": 90, "099": 100}


def load(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p)) if os.path.exists(p) else None


def best_scratch(run, prefix="scratch"):
    """Epoch-0 reference: the best-performing (stable) from-scratch run among scratch*/ dirs."""
    cands = [load(f"results/{run}/{d}/result.json") for d in [prefix] + [os.path.basename(x) for x in glob.glob(os.path.join(ROOT, f"results/{run}/{prefix}_*"))]]
    cands = [c for c in cands if c]
    return max(cands, key=lambda c: c["final_top1"]) if cands else None


def collect(run, protocol):
    """protocol 'full' -> finetune_ep*/ (+ finetune/ as ep 100, scratch*/ as ep 0); 'lowdata' -> lowdata_ep*/, lowdata_scratch/."""
    pts = {}
    if protocol == "full":
        sc = best_scratch(run)
        if sc:
            pts[0] = sc
        for p in glob.glob(os.path.join(ROOT, f"results/{run}/finetune_ep*/result.json")):
            e = re.search(r"finetune_ep(\d+)", p).group(1)
            pts[CKPT_EPOCHS.get(e, int(e) + 1)] = json.load(open(p))
        fin = load(f"results/{run}/finetune/result.json")
        if fin and 100 not in pts:
            pts[100] = fin
    else:
        sc = load(f"results/{run}/lowdata_scratch/result.json")
        if sc:
            pts[0] = sc
        for p in glob.glob(os.path.join(ROOT, f"results/{run}/lowdata_ep*/result.json")):
            e = re.search(r"lowdata_ep(\d+)", p).group(1)
            pts[CKPT_EPOCHS.get(e, int(e) + 1)] = json.load(open(p))
    return dict(sorted(pts.items()))


def table(protocol, key, title):
    data = {name: collect(run, protocol) for name, run in RUNS}
    epochs = sorted({e for d in data.values() for e in d})
    L = [f"### {title}\n", "| pretrain epochs | " + " | ".join(n for n, _ in RUNS) + " |", "|---|" + "---|" * len(RUNS)]
    for e in epochs:
        cells = []
        for name, _ in RUNS:
            r = data[name].get(e)
            cells.append(f"{r[key]:.1f}" if r else "–")
        L.append(f"| {e} | " + " | ".join(cells) + " |")
    return "\n".join(L), data


def main():
    out_md = [
        "# Downstream accuracy vs. I-JEPA pretraining epoch (ImageNet-100 val, 5,000 imgs, top-1 %)\n",
        "Pretraining: I-JEPA on ImageNet-1k, 100-epoch cosine schedule; 'pretrain epochs' = checkpoint after that many epochs "
        "(0 = random init, best stable from-scratch run). All numbers are full fine-tuning (no kNN / linear probe).\n",
    ]
    md_a, data_a = table("full", "final_top1", "A. Full IN-100 train set (126,689 imgs), 50-epoch fine-tune")
    md_a5, _ = table("full", "final_top5", "A. (top-5)")
    md_b, data_b = table("lowdata", "final_top1", "B. Low-data: 10% of IN-100 train (stratified, ~12.7k imgs), 100-epoch fine-tune")
    md_b5, _ = table("lowdata", "final_top5", "B. (top-5)")
    out_md += [md_a, "", md_a5, "", md_b, "", md_b5, ""]
    out_md.append("Recipes: ResNet-50 SGD lr 0.05@256 (scratch 0.1); ViT AdamW lr 5e-4@256 with layer decay 0.75 (scratch: lr 2.5e-4@256, no layer decay), "
                  "drop path 0.1, wd 0.05; label smoothing 0.1; RandomResizedCrop + flip; single center crop eval.")
    open(os.path.join(ROOT, "results/epoch_sweep.md"), "w").write("\n".join(out_md) + "\n")
    js = {"full": {n: {str(e): {"top1": r["final_top1"], "top5": r["final_top5"], "best_top1": r["best_top1"]} for e, r in d.items()} for n, d in data_a.items()},
          "lowdata": {n: {str(e): {"top1": r["final_top1"], "top5": r["final_top5"], "best_top1": r["best_top1"]} for e, r in d.items()} for n, d in data_b.items()}}
    json.dump(js, open(os.path.join(ROOT, "results/epoch_sweep.json"), "w"), indent=1)
    print("\n".join(out_md))


if __name__ == "__main__":
    main()
