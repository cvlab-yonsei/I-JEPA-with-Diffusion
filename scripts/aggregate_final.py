#!/usr/bin/env python3
"""Compare the improved JEPA recipe against the original I-JEPA runs -> results/final_comparison.md."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p)) if os.path.exists(p) else None


def top1(d, key="final_top1"):
    return f"{d[key]:.1f}" if d else "–"


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "v1"
    tag = sys.argv[2] if len(sys.argv) > 2 else "final"
    rows = []
    for short, name, old_ft, old_ld in [
        ("vits", "ViT-S/16", "results/ijepa_vits/finetune/result.json", "results/ijepa_vits/lowdata_ep099/result.json"),
        ("vitb", "ViT-B/16", "results/ijepa_vitb/finetune/result.json", "results/ijepa_vitb/lowdata_ep099/result.json"),
    ]:
        o_ft, o_ld = load(old_ft), load(old_ld)
        n_ft = load(f"results/{tag}_{variant}_{short}/finetune/result.json")
        n_ld = load(f"results/{tag}_{variant}_{short}/lowdata/result.json")
        if not (o_ft or n_ft):
            continue
        d_ft = f"{n_ft['final_top1'] - o_ft['final_top1']:+.1f}" if (n_ft and o_ft) else "–"
        d_ld = f"{n_ld['final_top1'] - o_ld['final_top1']:+.1f}" if (n_ld and o_ld) else "–"
        rows.append(f"| {name} | {top1(o_ft)} | {top1(n_ft)} | {d_ft} | {top1(o_ld)} | {top1(n_ld)} | {d_ld} |")
    L = ["# Improved JEPA recipe vs. the original I-JEPA implementation\n",
         "100-epoch pretraining on ImageNet-1k, identical fine-tuning recipes. ImageNet-100 val top-1 (%), "
         "5,000 images. `10%` is the low-data protocol (12.7k training images, 100-epoch fine-tune).\n",
         "| backbone | I-JEPA | improved | Δ | I-JEPA 10% | improved 10% | Δ |", "|---|---|---|---|---|---|---|"] + rows
    open(os.path.join(ROOT, "results/final_comparison.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
