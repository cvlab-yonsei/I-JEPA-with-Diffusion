#!/usr/bin/env python3
"""Aggregate JEPA method variants into results/variants.md (+ .json)."""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESC = {
    "baseline": "I-JEPA (baseline): per-image mask sizes, 4 target blocks predicted jointly",
    "v1": "+ official-style masking (per-batch block sizes) + each target block predicted independently",
    "v2": "v1 + isotropic-Gaussian regularization on the context embedding (LeJEPA-style)",
    "v3": "v1 + 4 register tokens + LayerScale",
    "v4": "v1 + data2vec-style targets (mean of the last 4 LayerNormed blocks)",
    "v5": "v1 + the winning extras combined",
    "w1": "v1 + MLP projector: the loss is taken in a projected space, not on the representation itself",
    "w2": "v1 + photometrically augmented context view (same crop), so the encoder must be appearance-invariant",
    "w3": "v1 + cross-attention predictor: mask tokens query a read-only context",
    "w4": "v1 + context levelled to the batch mean instead of truncated to the minimum (~60% more context)",
    "w5": "v1 + isotropic-Gaussian regularization at 1/10 the weight that failed in v2",
    "w2g": "w2 with the photometric augmentation moved to the GPU (control for the combinations)",
    "x1": "v1 + photometric context view + gentle isotropy regularization (w2 + w5)",
    "x2": "x1 + context levelled to the batch mean (w2 + w4 + w5)",
    "x3": "v1 + context levelled to the batch mean + gentle isotropy regularization (w4 + w5)",
    "n1": "w5 + distractor tokens: 25% of context tokens come from another image, the encoder must sort them out",
    "n2": "w5 + latent rollout: each block re-predicted with the other blocks' predictions as extra context",
    "n3": "w5 + saliency-weighted loss: target tokens weighted by how atypical the teacher token is in its image",
    "n4": "w5 + relational target: match the teacher's target-to-context similarity distribution (KL)",
    "n5": "w5 + dual teachers: also regress a slower EMA teacher with a second output half",
    "g1": "w5 + GRPO-style weighting, group = image tokens, linear, alpha 0.5",
    "g2": "w5 + GRPO-style weighting, group = image tokens, linear, alpha 1.0",
    "g3": "w5 + GRPO-style weighting, group = the image's 4 target blocks, linear, alpha 1.0",
    "g4": "w5 + GRPO-style weighting, group = image tokens, exponential, alpha 1.0",
    "s1": "w5 + stochastic predictor: 4 hypotheses per block from sampled latent codes, relaxed WTA + GRPO on the code sampler",
    "s2": "s1 without the GRPO term (multi-hypothesis relaxed WTA only, sampler fixed at N(0, I))",
    "s1_w5": "w5 re-run with pretraining seed 1 (noise control: same recipe, different seed)",
    "d1": "w5 + LightningDiT synthetic images: half of every epoch drawn from the generated pool (same steps)",
    "d2": "d1 with sibling targets: context from one generated sample, targets from its re-noised sibling (same crop)",
    "d3": "synthetic only: every epoch drawn from the generated pool (no real images)",
    "d4": "real images only; half served as (real, unconditional LightningDiT SDEdit regeneration t*=0.35) context/target pairs",
    "d5": "d4 with a stronger perturbation (t*=0.25)",
    "d6": "d4 with a weaker perturbation (t*=0.5)",
    "d7": "d4 with a curriculum: perturbation grows t*=0.5 -> 0.35 -> 0.25 over pretraining",
    "d8": "real images only; every image with all 3 regenerations (t*=0.5/0.35/0.25) as 4 contexts for the same real-image targets",
    "d9": "d4 + block-level InfoNCE: each predicted block vs. the other images' target blocks (negatives), weight 0.05",
    "d10": "d4 with only the target blocks regenerated (t*=0.35 inpainting); fixed per-image crop + 4 6x6 target blocks, context real, targets from the regeneration",
    "d10c": "control for d10: same fixed crops / blocks / direction, whole-image regeneration (d4's pool)",
    "d10_t025": "d10 with stronger target-only noise, t*=0.25",
    "d10_t000": "d10 with the target blocks redrawn from pure noise (t*=0, inpainting)",
    "d11": "inverse of d10: target blocks kept, everything else regenerated (t*=0.35); context from the regeneration, targets real",
    "d11c": "control for d11: same fixed crops / blocks / direction (context regenerated, targets real), whole-image regeneration",
    "d12": "d11's regenerations (target blocks kept, rest regenerated) with d4's random direction per pair",
    "d12c": "control for d12: same fixed crops / blocks, random direction, whole-image regeneration",
    "d13": "d10's target-only regenerations with random direction (grid cell: target-only x random)",
    "d14": "d11's target-kept regenerations with context real, targets from the regeneration (grid cell: target-kept x context real)",
    "d16_k2": "d4 with 2 regenerations per image (t*=0.35, noise seeds 0-1), one drawn at random per pair",
    "d16_k4": "d4 with 4 regenerations per image (t*=0.35, noise seeds 0-3), one drawn at random per pair",
    "d17": "d9 with InfoNCE negatives from the global batch (2048 images, all-gathered) instead of the per-GPU 512",
    "d18": "d17 at batch 4096 (1024 per GPU; lr scaled linearly) -> 4096-image InfoNCE negatives",
    "d18c": "control for d18: d4 at batch 4096 (lr scaled linearly), no InfoNCE",
    "d19": "d8-style batch with 4 regenerations per image (t*=0.35, seeds 0-3), N*(1+4) images, + InfoNCE over all of them (positives = same source image, global batch), weight 0.05",
    "d19c": "control for d19: same multi-version batch and JEPA loss, no InfoNCE",
    "d20": "d19 with the InfoNCE on its own views: independent crop, flip and colour jitter per version, half the tokens, MLP head (256); JEPA passes unchanged. Control = d19c",
    "d15": "d10's target-only regenerations with context from the regeneration, targets real (grid cell: target-only x context regenerated)",
}


def load(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "jepa_v2"
    rows, js = [], {}
    order = ["baseline", "v1", "v2", "v3", "v4", "v5", "w1", "w2", "w3", "w4", "w5", "w2g", "x1", "x2", "x3", "n1", "n2", "n3", "n4", "n5", "g1", "g2", "g3", "g4", "s1", "s2", "s1_w5", "d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "d10", "d10c", "d10_t025", "d10_t000", "d11", "d11c", "d12", "d12c", "d13", "d14", "d15", "d16_k2", "d16_k4", "d17", "d18", "d18c", "d19", "d19c", "d20"]
    found = sorted({re.search(rf"{tag}_(\w+)$", d).group(1)
                    for d in glob.glob(os.path.join(ROOT, f"results/{tag}_*")) if os.path.isdir(d)},
                   key=lambda v: order.index(v) if v in order else 99)
    base = None
    for v in found:
        ft, ld = load(f"results/{tag}_{v}/finetune/result.json"), load(f"results/{tag}_{v}/lowdata/result.json")
        if not ft and not ld:
            continue
        js[v] = {"finetune": ft and ft["final_top1"], "lowdata": ld and ld["final_top1"],
                 "finetune_top5": ft and ft["final_top5"], "lowdata_top5": ld and ld["final_top5"]}
        if v == "baseline":
            base = js[v]
        d_ft = f"{ft['final_top1'] - base['finetune']:+.1f}" if (ft and base and v != "baseline") else "–"
        d_ld = f"{ld['final_top1'] - base['lowdata']:+.1f}" if (ld and base and v != "baseline") else "–"
        rows.append(f"| {v} | {DESC.get(v, '')} | {ft['final_top1']:.1f} |" if ft else f"| {v} | {DESC.get(v, '')} | – |")
        rows[-1] += f" {d_ft} | {ld['final_top1']:.1f} | {d_ld} |" if ld else f" {d_ft} | – | – |"

    epochs = None
    a = load(f"logs/{tag}_baseline/args.json") or load(f"logs/{tag}_v1/args.json")
    if a:
        epochs, arch = a["epochs"], a["arch"]
    L = [f"# JEPA method variants ({arch if a else '?'}, {epochs}-epoch pretraining on ImageNet-1k)\n",
         "Both columns are full fine-tuning on ImageNet-100, top-1 (%) on the 5,000-image val set. "
         "`Δ` is the change from the baseline variant at the same pretraining budget.\n",
         "| variant | change | IN-100 full | Δ | IN-100 10% | Δ |", "|---|---|---|---|---|---|"] + rows
    open(os.path.join(ROOT, "results/variants.md"), "w").write("\n".join(L) + "\n")
    json.dump(js, open(os.path.join(ROOT, "results/variants.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
