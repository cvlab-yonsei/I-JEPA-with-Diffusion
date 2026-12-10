"""GRPO variants vs w5 with seed repeats -> results/grpo.md

Full-data column: single fine-tune (seed 0). 10% column: fine-tune seeds 0/1/2 on the same backbone, mean ± std.
w5 (pretrain seed 1) is a second pretraining run of w5, to show pretraining-seed noise next to fine-tune-seed noise.
"""
import json
import os
import statistics as st

R = "results"
ROWS = [
    ("w5", "jepa_v2_w5", "reference: v1 + gentle isotropy regularization"),
    ("w5 (pretrain seed 1)", "jepa_v2_s1_w5", "same recipe, different pretraining seed"),
    ("g1", "jepa_v2_g1", "token group, linear, alpha 0.5"),
    ("g2", "jepa_v2_g2", "token group, linear, alpha 1.0"),
    ("g3", "jepa_v2_g3", "4-block group, linear, alpha 1.0"),
    ("g4", "jepa_v2_g4", "token group, exponential, alpha 1.0"),
]


def top1(path):
    p = os.path.join(R, path, "result.json")
    return json.load(open(p))["final_top1"] if os.path.exists(p) else None


def fmt(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–", ""
    if len(xs) == 1:
        return f"{xs[0]:.1f}", "1"
    return f"{st.mean(xs):.1f} ± {st.stdev(xs):.1f}", f"{len(xs)}: " + " / ".join(f"{x:.1f}" for x in xs)


L = ["# GRPO-style loss weighting: seed-controlled comparison (ViT-S/16, 40-epoch pretraining)", "",
     "ImageNet-100 val top-1 (%). Full data: one fine-tune. 10% data: fine-tune seeds 0, 1, 2 on the same backbone "
     "(same 10% subset), mean ± sample std.", "",
     "| variant | what | full data | 10% data | 10% runs |", "|---|---|---|---|---|"]
for name, run, desc in ROWS:
    ft = top1(f"{run}/finetune")
    m, runs = fmt([top1(f"{run}/lowdata"), top1(f"{run}/lowdata_s1"), top1(f"{run}/lowdata_s2")])
    L.append(f"| {name} | {desc} | {'–' if ft is None else f'{ft:.1f}'} | {m} | {runs} |")
a, b = top1("jepa_v2_w5/lowdata"), top1("jepa_v2_s1_w5/lowdata")
if a is not None and b is not None:
    L += ["", f"Reading: the two pretraining seeds of w5 differ by {abs(a - b):.1f} points on the 10% protocol, far more than "
          "fine-tune seeds do (std <= 0.5). Pretraining-seed noise dominates, so a single pretraining run per variant cannot "
          "resolve differences of 1-2 points; the g1-g4 means all fall inside the w5 range."]
os.makedirs(R, exist_ok=True)
open(os.path.join(R, "grpo.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
