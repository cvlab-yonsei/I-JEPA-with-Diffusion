"""JEPA pretraining with selectable method variants (DDP, bf16).

`--variant baseline` reproduces `train_ijepa_vit.py` exactly, so every variant is trained by the same code path
and differences come only from the flags below:

  --mask  peritem|perbatch    block sizes per image (baseline) vs. once per batch (official-style, less truncation)
  --pred  joint|independent   all target blocks in one predictor sequence (baseline) vs. one pass per block
  --target last|multilayer    final-block features (baseline) vs. mean of the last K LayerNormed blocks (data2vec)
  --reg   none|sigreg|vicreg  extra regularizer on the context embedding distribution
  --registers N / --layerscale V   architectural extensions of the encoder

Launch: torchrun --nproc_per_node=4 ijepa/train_jepa_v2.py --arch vit_small_patch16_224 --variant v1 --out logs/...
"""
import argparse
import contextlib
import copy
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ijepa.data import (IMAGENET_MEAN, IMAGENET_STD, ImageListDataset, IndexMaskCollator,  # noqa: E402
                        list_imagefolder, pretrain_transform)
from ijepa.jepa_v2 import (REGULARIZERS, BlockMaskCollator, CrossPredictor, Projector, TwoViewTransform,  # noqa: E402
                           photometric_gpu, raw_transform, rrc_flip_gpu)
from ijepa.jepa_grpo import FORMS as GRPO_FORMS, SCOPES as GRPO_SCOPES, grpo_weights, per_token_error, weight_stats  # noqa: E402
from ijepa.jepa_sgrpo import StochasticIndexPredictor, sgrpo_loss  # noqa: E402
from ijepa.synth_data import (CurriculumSampler, MixedDataset, MixSampler, SDEditMultiDataset,  # noqa: E402
                              SDEditPairDataset, SDEditRegionPairDataset, REGION_BLOCK, REGION_BLOCKS,  # noqa: E402
                              list_sdedit, list_synth)  # noqa: E402
from ijepa.jepa_novel import others_index, relational_loss, saliency_weights, weighted_smooth_l1  # noqa: E402
from ijepa.models import IndexPredictor, ema_update  # noqa: E402
from ijepa.train_ijepa import cosine, lr_at, setup_dist  # noqa: E402
from ijepa.vit import ViTEncoder  # noqa: E402

# Named variants: everything a variant changes relative to the baseline lives here.
VARIANTS = {
    "baseline": dict(),
    "v1": dict(mask="perbatch", pred="independent"),
    "v2": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.1),
    "v3": dict(mask="perbatch", pred="independent", registers=4, layerscale=1e-4),
    "v4": dict(mask="perbatch", pred="independent", target="multilayer", target_layers=4),
    # second round: change the prediction path or the task rather than constraining the representation
    "w1": dict(mask="perbatch", pred="independent", projector=384),
    "w2": dict(mask="perbatch", pred="independent", two_view=True),
    "w3": dict(mask="perbatch", pred="independent", predictor="cross"),
    "w4": dict(mask="perbatch", pred="independent", pad_context=True),
    "w5": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01),
    # third round: combinations of what helped (w2 photometric context, w4 context levelling, w5 gentle sigreg)
    "w2g": dict(mask="perbatch", pred="independent", two_view=True, aug="gpu"),
    "x1": dict(mask="perbatch", pred="independent", two_view=True, aug="gpu", reg="sigreg", reg_weight=0.01),
    "x2": dict(mask="perbatch", pred="independent", two_view=True, aug="gpu", reg="sigreg", reg_weight=0.01,
               pad_context=True),
    "x3": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, pad_context=True),
    # fourth round: new objectives (see ijepa/jepa_novel.py), each added alone on top of w5
    "n1": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, distract=0.25),
    "n2": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, rollout=True),
    "n3": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, saliency=True),
    "n4": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, relational=0.5),
    "n5": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, aux_ema=0.9995),
    # GRPO-style group-relative reweighting (ijepa/jepa_grpo.py), each on top of w5
    "g1": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, grpo="token", grpo_form="linear", grpo_alpha=0.5),
    "g2": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, grpo="token", grpo_form="linear", grpo_alpha=1.0),
    "g3": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, grpo="block", grpo_form="linear", grpo_alpha=1.0),
    "g4": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, grpo="token", grpo_form="exp", grpo_alpha=1.0),
    # stochastic multi-hypothesis predictor + GRPO on a latent-code sampler (ijepa/jepa_sgrpo.py), on top of w5
    "s1": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sgrpo=4),
    "s2": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sgrpo=4, sg_pg=0.0),  # no GRPO: WTA only
    # LightningDiT synthetic images (ijepa/synth_data.py, synth/), on top of w5, same number of steps
    "d1": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, synth_ratio=0.5),
    "d2": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, synth_ratio=0.5, synth_pairs=True),
    "d3": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, synth_ratio=1.0),  # synthetic only
    # real images only; half of them served as (real, unconditional SDEdit regeneration) pairs (synth/sdedit_real.py)
    "d4": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5),           # t* 0.35
    "d5": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5,
               sdedit="data/sdedit_ldit_t025"),                                                               # stronger
    "d6": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5,
               sdedit="data/sdedit_ldit_t050"),                                                               # weaker
    # curriculum: perturbation grows from t* 0.5 to 0.35 to 0.25 over training (CurriculumSampler)
    "d7": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5,
               sdedit="data/sdedit_ldit_t050,data/sdedit_ldit,data/sdedit_ldit_t025"),
    # d8: every real image with all three regenerations in the same batch; each of the 4 versions is a context whose
    # predictions regress the same targets (target encoder on the real image)
    "d8": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, mv=True,
               sdedit="data/sdedit_ldit_t050,data/sdedit_ldit,data/sdedit_ldit_t025"),
    # d9: d4 + block-level InfoNCE: each predicted block must be closer to its own target block than to the
    # target blocks of the other images in the batch (negatives)
    "d9": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, nce=0.05),
    # d10: only the target blocks are regenerated (synth/sdedit_region.py, t* 0.35). Pairs use the image's fixed
    # region_plan (token-aligned 224 crop, 4 target blocks of 6 x 6) with context = real image, targets = regeneration.
    "d10": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                sdedit="data/sdedit_region_t035"),
    # d10c: control for d10 -- identical pairs, plans and direction, but the whole image regenerated (d4's pool)
    "d10c": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                 sdedit="data/sdedit_ldit"),
    # d10 at stronger target-only perturbation: t* 0.25, and t* 0 (target blocks redrawn from pure noise = inpainting)
    "d10_t025": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                     sdedit="data/sdedit_region_t025"),
    "d10_t000": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                     sdedit="data/sdedit_region_t000"),
    # d11: the inverse of d10 -- target blocks kept, everything else regenerated (t* 0.35); context from the
    # regeneration, targets from the real image (their pixels are the same in both)
    "d11": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                region_ctx_regen=True, sdedit="data/sdedit_region_inv_t035"),
    # d11c: control for d11 -- same plans and direction (context regenerated, targets real), whole-image regeneration
    "d11c": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                 region_ctx_regen=True, sdedit="data/sdedit_ldit"),
    # d12: d11's regenerations (target blocks kept, rest regenerated) with d4's random direction per pair
    "d12": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                region_random_dir=True, sdedit="data/sdedit_region_inv_t035"),
    # d12c: control for d12 -- same plans, random direction, whole-image regeneration
    "d12c": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                 region_random_dir=True, sdedit="data/sdedit_ldit"),
    # d13-d15 fill the (regenerated region x direction) grid on the same fixed plans:
    # d13: target-only regenerations (d10's data), random direction
    "d13": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                region_random_dir=True, sdedit="data/sdedit_region_t035"),
    # d14: target-kept regenerations (d11's data), context real / targets from the regeneration (d10's direction)
    "d14": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                sdedit="data/sdedit_region_inv_t035"),
    # d15: target-only regenerations (d10's data), context from the regeneration / targets real (d11's direction)
    "d15": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, region=True,
                region_ctx_regen=True, sdedit="data/sdedit_region_t035"),
    # d16_k*: d4 with K regenerations per image (t* 0.35, noise seeds 0..K-1); every pair uses one of them at random.
    # K = 1 is d4 itself.
    "d16_k2": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, sdedit_copies=True,
                   sdedit="data/sdedit_ldit,data/sdedit_ldit_s1"),
    "d16_k4": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, sdedit_copies=True,
                   sdedit="data/sdedit_ldit,data/sdedit_ldit_s1,data/sdedit_ldit_s2,data/sdedit_ldit_s3"),
    # d17: d9 with the InfoNCE negatives taken from the global batch (2048 images, all-gathered) instead of the
    # per-GPU batch (512); nothing else changes
    "d17": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, nce=0.05,
                nce_global=True),
    # d18: d17 with twice the batch (1024 per GPU = 4096 images, so 4096-image negatives); lr scales with the batch
    "d18": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, nce=0.05,
                nce_global=True, bs=1024),
    # d18c: control for d18 -- d4 at the same 4096 batch, no InfoNCE
    "d18c": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, sdedit_prob=0.5, bs=1024),
    # d19: d8-style multi-version batch with K = 4 regenerations per image (t* 0.35, seeds 0-3): every sample carries
    # N * (1 + K) images, each version is a context for the real image's targets, plus an InfoNCE over all of them
    # (positives = versions of the same image, negatives = every version of every other image in the global batch)
    "d19": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, mv=True, mv_nce=0.05,
                sdedit="data/sdedit_ldit,data/sdedit_ldit_s1,data/sdedit_ldit_s2,data/sdedit_ldit_s3"),
    # d19c: control for d19 -- same multi-version batch and JEPA loss, no InfoNCE
    "d19c": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, mv=True,
                 sdedit="data/sdedit_ldit,data/sdedit_ldit_s1,data/sdedit_ldit_s2,data/sdedit_ldit_s3"),
    # d20: d19 with the contrast on its own views. d19 collapsed: its versions share crop, flip and (at t* 0.35)
    # colours and layout, so they are matched pixel for pixel. Here every version of every image gets an independent
    # random resized crop + flip + colour jitter / grayscale / blur for the contrast only, embedded through an MLP
    # head (SimCLR-style); the JEPA passes are unchanged. Half of each view's patch tokens (random, FLIP-style) enter
    # the encoder: the contrast costs an extra no-graph pass and a full pass per version. Control = d19c.
    "d20": dict(mask="perbatch", pred="independent", reg="sigreg", reg_weight=0.01, mv=True, mv_nce=0.05,
                mv_nce_aug=True, mv_nce_head=256, mv_nce_keep=98,
                sdedit="data/sdedit_ldit,data/sdedit_ldit_s1,data/sdedit_ldit_s2,data/sdedit_ldit_s3"),
}


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="baseline", choices=sorted(VARIANTS))
    p.add_argument("--data", default="/dataset/imagenet/train")
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="vit_small_patch16_224")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--bs", type=int, default=None, help="per-GPU batch (default 512, i.e. 2048 on 4 GPUs)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=float, default=None, help="warmup epochs (default: 15%% of the schedule)")
    p.add_argument("--wd", type=float, nargs=2, default=(0.04, 0.4))
    p.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0))
    p.add_argument("--pred-dim", type=int, default=384)
    p.add_argument("--pred-depth", type=int, default=6)
    p.add_argument("--pred-heads", type=int, default=6)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--crop-scale", type=float, nargs=2, default=(0.3, 1.0))
    p.add_argument("--num-targets", type=int, default=None)
    p.add_argument("--target-scale", type=float, nargs=2, default=(0.15, 0.2))
    p.add_argument("--context-scale", type=float, nargs=2, default=None)
    p.add_argument("--min-keep", type=int, default=10)
    # variant knobs (CLI overrides the variant table)
    p.add_argument("--mask", choices=["peritem", "perbatch"], default=None)
    p.add_argument("--pred", choices=["joint", "independent"], default=None)
    p.add_argument("--target", choices=["last", "multilayer"], default=None)
    p.add_argument("--target-layers", type=int, default=None)
    p.add_argument("--reg", choices=sorted(REGULARIZERS), default=None)
    p.add_argument("--reg-weight", type=float, default=None)
    p.add_argument("--registers", type=int, default=None)
    p.add_argument("--layerscale", type=float, default=None)
    p.add_argument("--projector", type=int, default=None, help="output dim of an MLP head the loss is taken in (0 = off)")
    p.add_argument("--two-view", action="store_true", default=None, help="photometrically augmented context view")
    p.add_argument("--aug", choices=["cpu", "gpu"], default=None, help="where the photometric augmentation runs")
    p.add_argument("--distract", type=float, default=None, help="n1: fraction of context tokens taken from another image")
    p.add_argument("--rollout", action="store_true", default=None, help="n2: re-predict blocks with other predictions as context")
    p.add_argument("--saliency", action="store_true", default=None, help="n3: weight target tokens by teacher atypicality")
    p.add_argument("--relational", type=float, default=None, help="n4: weight of the context-similarity KL")
    p.add_argument("--rel-tau", type=float, default=0.1)
    p.add_argument("--aux-ema", type=float, default=None, help="n5: start momentum of a second, slower teacher (0 = off)")
    p.add_argument("--grpo", choices=GRPO_SCOPES, default=None, help="group-relative loss weighting: group = image tokens or blocks")
    p.add_argument("--grpo-form", choices=GRPO_FORMS, default=None, help="linear: w = 1 + alpha*A, exp: w ~ exp(alpha*A)")
    p.add_argument("--grpo-alpha", type=float, default=None, help="strength; 0 reproduces the unweighted loss")
    p.add_argument("--grpo-clip", type=float, default=None, help="advantage clip c (PPO-style trust region)")
    p.add_argument("--grpo-wmin", type=float, default=None, help="floor on linear weights before renormalization")
    p.add_argument("--grpo-warmup", type=float, default=None, help="epochs over which alpha ramps from 0 (default 10%% of training)")
    p.add_argument("--sgrpo", type=int, default=None, help="s-series: hypotheses G per condition (0 = deterministic predictor)")
    p.add_argument("--sg-depth", type=int, default=None, help="predictor blocks run once per hypothesis (the rest is shared)")
    p.add_argument("--sg-code", type=int, default=None, help="dimension of the sampled latent code")
    p.add_argument("--sg-eta", type=float, default=None, help="relaxed winner-takes-all: weight spread over all hypotheses")
    p.add_argument("--sg-pg", type=float, default=None, help="weight of the GRPO policy-gradient term on the sampler (0 = off)")
    p.add_argument("--sg-kl", type=float, default=None, help="KL(sampler || N(0, I)) coefficient, relative to the PG term")
    p.add_argument("--sg-clip", type=float, default=None, help="advantage clip")
    p.add_argument("--sg-warmup", type=float, default=None, help="epochs over which the PG weight ramps from 0 (default 10%%)")
    p.add_argument("--synth", default="data/synth_ldit", help="LightningDiT pool written by synth/generate.py")
    p.add_argument("--sdedit", default=None, help="regenerated real images written by synth/sdedit_real.py; "
                   "comma-separated roots = levels ordered weak -> strong, used as a curriculum")
    p.add_argument("--sdedit-prob", type=float, default=None, help="d4: probability a sample is a (real, regenerated) pair")
    p.add_argument("--sdedit-copies", action="store_true", default=None,
                   help="d16: the comma-separated --sdedit roots are regenerations of one level (different seeds); "
                   "every pair picks one at random instead of a curriculum")
    p.add_argument("--mv", action="store_true", default=None,
                   help="d8: all versions (real + every --sdedit level) of each image are contexts for the real targets")
    p.add_argument("--nce", type=float, default=None, help="d9: weight of the block-level InfoNCE term")
    p.add_argument("--region", action="store_true", default=None,
                   help="d10: pairs use the fixed per-image region_plan (crop + target blocks), context real, targets regenerated")
    p.add_argument("--region-ctx-regen", action="store_true", default=None,
                   help="d11: with --region, context from the regeneration and targets from the real image")
    p.add_argument("--region-random-dir", action="store_true", default=None,
                   help="d12: with --region, either direction with probability 1/2 per pair")
    p.add_argument("--nce-tau", type=float, default=None, help="InfoNCE temperature")
    p.add_argument("--mv-nce", type=float, default=None,
                   help="d19: weight of the InfoNCE over all versions of all images (positives = same source image)")
    p.add_argument("--mv-nce-tau", type=float, default=None, help="d19 InfoNCE temperature")
    p.add_argument("--mv-nce-aug", action="store_true", default=None,
                   help="d20: the version contrast runs on independently augmented views (crop, flip, colour)")
    p.add_argument("--mv-nce-scale", type=float, nargs=2, default=None, help="d20 crop scale of the contrast views")
    p.add_argument("--mv-nce-head", type=int, default=None, help="d20: MLP head output dim for the contrast (0 = none)")
    p.add_argument("--mv-nce-keep", type=int, default=None,
                   help="d20: random patch tokens per contrast view that enter the encoder (0 = all)")
    p.add_argument("--nce-global", action="store_true", default=None,
                   help="d17: InfoNCE negatives from the all-gathered global batch instead of the per-GPU batch")
    p.add_argument("--synth-ratio", type=float, default=None, help="d-series: fraction of each epoch drawn from the pool")
    p.add_argument("--synth-pairs", action="store_true", default=None,
                   help="d2: context from one sibling, targets from the other (same crop)")
    p.add_argument("--predictor", choices=["self", "cross"], default=None)
    p.add_argument("--pad-context", action="store_true", default=None, help="keep all context tokens instead of truncating")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--resume", default="")
    p.add_argument("--keep-full-ckpts", action="store_true",
                   help="also keep full optimizer state at periodic epochs (default: EMA backbone only)")
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--print-freq", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-dir", default="logs/cache")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--limit-samples", type=int, default=0)
    p.add_argument("--classes", default="", help="class-list JSON (e.g. imagenet100_classes.json): pretrain on these classes only")
    a = p.parse_args()
    defaults = dict(mask="peritem", pred="joint", target="last", target_layers=4, reg="none", reg_weight=0.05,
                    registers=0, layerscale=0.0, projector=0, two_view=False, predictor="self", pad_context=False, aug="gpu", distract=0.0, rollout=False, saliency=False,
                    relational=0.0, aux_ema=0.0, grpo="off", grpo_form="linear", grpo_alpha=1.0, grpo_clip=2.0,
                    grpo_wmin=0.1, sgrpo=0, sg_depth=2, sg_code=32, sg_eta=0.05, sg_pg=1.0, sg_kl=0.05, sg_clip=3.0,
                    synth_ratio=0.0, synth_pairs=False, sdedit_prob=0.0, sdedit="data/sdedit_ldit", mv=False, nce=0.0, nce_tau=0.1, nce_global=False, mv_nce=0.0, mv_nce_tau=0.1, mv_nce_aug=False, mv_nce_scale=(0.2, 1.0), mv_nce_head=0, mv_nce_keep=0, bs=512, region=False, region_ctx_regen=False, region_random_dir=False, sdedit_copies=False,
                    num_targets=4, context_scale=(0.85, 1.0))
    defaults.update(VARIANTS[a.variant])
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.warmup is None:
        a.warmup = max(1.0, 0.15 * a.epochs)
    assert (a.mask == "perbatch") == (a.pred == "independent"), \
        "per-block targets (mask=perbatch) and independent prediction go together"
    if a.grpo_warmup is None:
        a.grpo_warmup = 0.1 * a.epochs
    if a.sg_warmup is None:
        a.sg_warmup = 0.1 * a.epochs
    if a.sgrpo:
        assert a.pred == "independent" and a.predictor == "self" and not a.projector, "s-series builds on w5"
        assert not (a.distract or a.rollout or a.saliency or a.relational or a.aux_ema or a.grpo != "off"), \
            "s-series is not combined with the n/g-series objectives"
    if a.synth_pairs:
        assert a.synth_ratio > 0, "--synth-pairs needs pool samples (--synth-ratio > 0)"
    if a.synth_ratio or a.sdedit_prob:
        assert not a.two_view, "the pair path of the d-series reuses the two-view slot"
        assert not (a.synth_ratio and a.sdedit_prob), "d4 (regenerated real images) is not mixed with the d1-d3 pool"
    if a.mv or a.nce:
        assert a.pred == "independent" and a.predictor == "self" and not (a.projector or a.sgrpo or a.two_view), \
            "d8/d9 build on d4 (w5-style independent prediction)"
        assert not (a.distract or a.rollout or a.saliency or a.relational or a.aux_ema or a.grpo != "off"), \
            "d8/d9 are not combined with the n/g-series objectives"
    if a.region:
        assert a.sdedit_prob and a.mask == "perbatch" and a.num_targets == REGION_BLOCKS and a.size == 224 \
            and "," not in a.sdedit and not (a.nce or a.mv), "d10 = d4-style pairs with one regeneration level, ViT/16 at 224"
    assert a.region or not (a.region_ctx_regen or a.region_random_dir), "direction options need --region"
    assert not (a.region_ctx_regen and a.region_random_dir), "pick one direction option"
    if a.sdedit_copies:
        assert a.sdedit_prob and "," in a.sdedit and not (a.region or a.mv or a.nce), "d16 = d4 with K regenerations"
    if a.mv:
        assert not (a.synth_ratio or a.sdedit_prob), "d8 replaces the d4 pairs"
    assert a.mv or not a.mv_nce, "d19's version contrast needs the multi-version batch (--mv)"
    assert not (a.mv_nce and a.nce), "one InfoNCE term at a time"
    assert a.mv_nce_aug or not (a.mv_nce_head or a.mv_nce_keep), "head / token keep belong to d20's own views"
    assert a.mv_nce or not a.mv_nce_aug, "d20's views need the version contrast (--mv-nce)"
    if a.distract or a.rollout or a.saliency or a.relational or a.aux_ema or a.grpo != "off":
        assert a.pred == "independent" and not a.projector, "n-series options assume v1-style independent prediction"
        assert not (a.rollout and a.aux_ema), "rollout feeds predictions back as context, which needs a single head"
    return a


def block_nce(pred, h_t, B, T, tau, gather=False):
    """d9: block-level InfoNCE. pred, h_t: (B*T, Kt, D), image-major. Each predicted target block (mean over its tokens)
    has to pick its own target block out of every target block in the local batch. The image's other blocks are left
    out (they may overlap it), so the negatives are the blocks of the other B - 1 images. Targets carry no gradient.
    gather=True (d17/d18): the target blocks of every GPU's batch are all-gathered first, so the negatives come from
    the whole global batch (world * B - 1 images) instead of the local one. Returns (loss, top-1 accuracy)."""
    p = F.normalize(pred.float().mean(1), dim=-1)
    t = F.normalize(h_t.float().mean(1), dim=-1).detach()
    off, n_img = 0, B
    if gather and dist.is_initialized() and dist.get_world_size() > 1:
        buf = [torch.empty_like(t) for _ in range(dist.get_world_size())]
        dist.all_gather(buf, t.contiguous())
        off, n_img, t = dist.get_rank() * B * T, dist.get_world_size() * B, torch.cat(buf)
    logits = p @ t.t() / tau
    col = torch.arange(n_img * T, device=p.device)
    labels = col[off: off + B * T]
    other_block = (labels[:, None] // T == col[None, :] // T) & (labels[:, None] != col[None, :])
    logits = logits.masked_fill(other_block, float("-inf"))
    return F.cross_entropy(logits, labels), (logits.argmax(1) == labels).float().mean().detach()


class GatherLayer(torch.autograd.Function):
    """all_gather along dim 0 that passes gradients back to the rank that owns each slice (summed over ranks)."""

    @staticmethod
    def forward(ctx, x):
        out = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x.contiguous())
        return torch.cat(out)

    @staticmethod
    def backward(ctx, g):
        g = g.contiguous()
        dist.all_reduce(g)
        n = g.shape[0] // dist.get_world_size()
        return g[dist.get_rank() * n: (dist.get_rank() + 1) * n]


def version_nce(e, tau):
    """d19: multi-positive InfoNCE over every version of every image in the global batch. e: (B, V, D) L2-normalised
    embeddings of the local images' V versions (real + regenerations). Every one of the B*V local embeddings is an
    anchor against all world*B*V embeddings (all-gathered, gradients flow back to their owners); its positives are the
    other V - 1 versions of the same image, everything from other images is a negative, itself is left out.
    Returns (loss averaged over anchors and positives, fraction of anchors whose nearest embedding is a positive)."""
    B, V, D = e.shape
    a = e.reshape(B * V, D)
    keys, off = a, 0
    if dist.is_initialized() and dist.get_world_size() > 1:
        keys, off = GatherLayer.apply(a), dist.get_rank() * B * V
    logits = a @ keys.t() / tau
    col = torch.arange(keys.shape[0], device=e.device)
    row = col[off: off + B * V]
    self_ = row[:, None] == col[None, :]
    pos = (row[:, None] // V == col[None, :] // V) & ~self_
    logp = torch.log_softmax(logits.masked_fill(self_, float("-inf")), dim=1)
    loss = -(logp.masked_fill(~pos, 0.0).sum(1) / pos.sum(1)).mean()
    acc = pos.gather(1, logits.masked_fill(self_, float("-inf")).argmax(1, keepdim=True)).float().mean()
    return loss, acc.detach()


def param_groups(modules):
    decay, no_decay = [], []
    for m in modules:
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            flat = p.ndim <= 1 or n.endswith("mask_token") or "pos_embed" in n or "reg_token" in n
            (no_decay if flat else decay).append(p)
    return [{"params": decay, "decay": True}, {"params": no_decay, "weight_decay": 0.0, "decay": False}]


def main():
    args = get_args()
    rank, world, local = setup_dist()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda", local)
    os.makedirs(args.out, exist_ok=True)

    def log(*a):
        if is_main:
            msg = " ".join(str(x) for x in a)
            print(msg, flush=True)
            with open(os.path.join(args.out, "train.log"), "a") as f:
                f.write(msg + "\n")

    # ---------------- model ----------------
    encoder = ViTEncoder(args.arch, registers=args.registers, layerscale=args.layerscale).to(dev)
    grid = encoder.grid
    projector = Projector(encoder.embed_dim, out=args.projector).to(dev) if args.projector else None
    con_head = Projector(encoder.embed_dim, out=args.mv_nce_head).to(dev) if args.mv_nce_head else None   # d20
    pred_dim_in = projector.out_dim if projector else encoder.embed_dim
    PredCls = CrossPredictor if args.predictor == "cross" else IndexPredictor
    n_heads = 2 if args.aux_ema else 1
    if args.sgrpo:
        predictor = StochasticIndexPredictor(pred_dim_in, args.pred_dim, args.pred_depth, args.pred_heads, grid,
                                             hyp_depth=args.sg_depth, code_dim=args.sg_code).to(dev)
    else:
        predictor = PredCls(pred_dim_in, args.pred_dim, args.pred_depth, args.pred_heads, grid,
                            out_dim=pred_dim_in * n_heads).to(dev)
    enc_ddp = DDP(encoder, device_ids=[local]) if world > 1 else encoder
    pred_ddp = DDP(predictor, device_ids=[local]) if world > 1 else predictor
    proj_fwd = (DDP(projector, device_ids=[local]) if world > 1 else projector) if projector else None
    target_encoder = copy.deepcopy(encoder)
    target_projector = copy.deepcopy(projector) if projector else None
    aux_teacher = copy.deepcopy(encoder) if args.aux_ema else None
    for m_ in [target_encoder] + ([target_projector] if target_projector else []) + ([aux_teacher] if aux_teacher else []):
        for p in m_.parameters():
            p.requires_grad_(False)
    log(f"[variant] {args.variant}: mask={args.mask} pred={args.pred} target={args.target}"
        f"{'(' + str(args.target_layers) + ' layers)' if args.target == 'multilayer' else ''} "
        f"reg={args.reg}{'@' + str(args.reg_weight) if args.reg != 'none' else ''} "
        f"registers={args.registers} layerscale={args.layerscale} projector={args.projector} "
        f"two_view={args.two_view}({args.aug}) predictor={args.predictor} num_targets={args.num_targets} "
        f"context_scale={tuple(args.context_scale)} pad_context={args.pad_context} | distract={args.distract} "
        f"rollout={args.rollout} saliency={args.saliency} relational={args.relational} aux_ema={args.aux_ema} | "
        f"grpo={args.grpo}" + (f"({args.grpo_form}, alpha {args.grpo_alpha}, clip {args.grpo_clip}, wmin {args.grpo_wmin}, "
                                f"warmup {args.grpo_warmup:g} ep)" if args.grpo != "off" else "")
        + (f" | sgrpo G={args.sgrpo} depth {args.sg_depth} code {args.sg_code} eta {args.sg_eta} pg {args.sg_pg} "
           f"kl {args.sg_kl} clip {args.sg_clip} warmup {args.sg_warmup:g} ep" if args.sgrpo else "")
        + (f" | synth {args.synth} ratio {args.synth_ratio} pairs {args.synth_pairs}" if args.synth_ratio else "")
        + (f" | sdedit {args.sdedit} prob {args.sdedit_prob}" if args.sdedit_prob else "")
        + (f" | region plan: {REGION_BLOCKS} fixed {REGION_BLOCK}x{REGION_BLOCK} target blocks, context "
           f"{'random' if args.region_random_dir else 'regenerated' if args.region_ctx_regen else 'real'}" if args.region else "")
        + (f" | multi-version {args.sdedit}" if args.mv else "")
        + (f" | nce {args.nce} tau {args.nce_tau} negatives {'global' if args.nce_global else 'per-GPU'} batch"
           if args.nce else "")
        + (f" | version InfoNCE {args.mv_nce} tau {args.mv_nce_tau} (global batch, gradient-cached)" if args.mv_nce else "")
        + (f" on own views: crop scale {tuple(args.mv_nce_scale)} + flip + photometric, head {args.mv_nce_head or 'none'}, "
           f"tokens {args.mv_nce_keep or 'all'}" if args.mv_nce_aug else ""))
    log(f"[model] {args.arch} encoder {sum(p.numel() for p in encoder.parameters() if p.requires_grad)/1e6:.1f}M "
        f"(dim {encoder.embed_dim}, grid {grid}x{grid}) | predictor {sum(p.numel() for p in predictor.parameters())/1e6:.1f}M")

    # ---------------- data ----------------
    wnids = [c["wnid"] for c in json.load(open(args.classes))["classes"]] if args.classes else None
    samples, classes = list_imagefolder(args.data, cache_dir=args.cache_dir, wnids=wnids)
    if args.limit_samples:
        samples = samples[: args.limit_samples]
    if args.two_view:
        tf = raw_transform(args.size, tuple(args.crop_scale)) if args.aug == "gpu" \
            else TwoViewTransform(args.size, tuple(args.crop_scale))
    else:
        tf = pretrain_transform(args.size, tuple(args.crop_scale))
    if args.sdedit_prob or args.mv:   # d4-d9: real images only, with their regenerations
        roots = args.sdedit.split(",")
        levels = [list_sdedit(r, samples, args.data) for r in roots]
        mv_names = ["real"]
        for r, reg_ in zip(roots, levels):
            n_have = sum(x is not None for x in reg_)
            assert n_have, f"no finished chunks under {r}"
            t_star = json.load(open(os.path.join(r, 'gen_args.json')))['t_star']
            mv_names.append(f"t{t_star}")
            log(f"[sdedit] {n_have} of {len(samples)} images have a regeneration in {r} (t* {t_star})")
        if args.sdedit_copies:
            assert len(set(mv_names[1:])) == 1, f"--sdedit-copies needs one t* across roots, got {mv_names[1:]}"
    if args.synth_ratio:   # d-series: real + LightningDiT pool, same epoch length as the real-only runs
        synth = list_synth(args.synth)
        assert synth, f"no finished chunks under {args.synth}"
        ds = MixedDataset(samples, synth, args.size, tuple(args.crop_scale), pairs=args.synth_pairs)
        sampler = MixSampler(len(samples), len(synth), args.synth_ratio, world, rank, seed=args.seed)
        log(f"[synth] pool {len(synth)} images ({len(synth) // 1000} per class) from {args.synth} | "
            f"{sampler.n_syn} of {sampler.total} samples per epoch synthetic | pairs {args.synth_pairs}")
    elif args.mv:
        ds = SDEditMultiDataset(samples, levels, args.size, tuple(args.crop_scale))
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
        log(f"[mv] every sample = {len(mv_names)} versions ({' '.join(mv_names)}) of one center crop, "
            f"each a context for the real image's targets")
    elif args.sdedit_prob and args.region:
        ds = SDEditRegionPairDataset(samples, levels[0], args.size, tuple(args.crop_scale), prob=args.sdedit_prob,
                                     context_regen=args.region_ctx_regen, random_dir=args.region_random_dir)
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
        log(f"[sdedit] pair probability {args.sdedit_prob} | region plans: token-aligned crop, "
            f"{REGION_BLOCKS} x {REGION_BLOCK}^2 target blocks, [target, context] = "
            + ("random per pair" if args.region_random_dir else "[real, regenerated]" if args.region_ctx_regen
               else "[regenerated, real]"))
    elif args.sdedit_prob:
        ds = SDEditPairDataset(samples, levels if len(levels) > 1 else levels[0], args.size, tuple(args.crop_scale),
                               prob=args.sdedit_prob, copies=args.sdedit_copies)
        if len(levels) > 1 and not args.sdedit_copies:
            sampler = CurriculumSampler(len(samples), len(levels), args.epochs, world, rank, seed=args.seed)
        else:
            sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
        log(f"[sdedit] pair probability {args.sdedit_prob} | "
            + (f"{len(levels)} regenerations per image (seeds), one drawn per pair" if args.sdedit_copies
               else f"curriculum over {len(levels)} levels, weak -> strong" if len(levels) > 1 else "single level"))
    else:
        ds = ImageListDataset(samples, tf)
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
    mask_kw = dict(grid=grid, num_targets=args.num_targets, target_scale=tuple(args.target_scale),
                   context_scale=tuple(args.context_scale), min_keep=args.min_keep)
    collator = BlockMaskCollator(**mask_kw, pad_context=args.pad_context,
                                 fixed_target=(REGION_BLOCK, REGION_BLOCK) if args.region else None) \
        if args.mask == "perbatch" \
        else IndexMaskCollator(**mask_kw)
    loader = DataLoader(ds, batch_size=args.bs, sampler=sampler, num_workers=args.workers, pin_memory=True,
                        drop_last=True, collate_fn=collator, persistent_workers=args.workers > 0, prefetch_factor=4)
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.warmup * steps_per_epoch)
    grpo_warm_steps = max(1, int(args.grpo_warmup * steps_per_epoch))
    sg_warm_steps = max(1, int(args.sg_warmup * steps_per_epoch))
    total_bs = args.bs * world
    peak_lr = args.lr * total_bs / 2048
    log(f"[data] {len(samples)} images, {len(classes)} classes | steps/epoch {steps_per_epoch} | total bs {total_bs} "
        f"| peak lr {peak_lr:.2e} | warmup {args.warmup:.1f} ep | wd {args.wd[0]}->{args.wd[1]}")

    online = [encoder, predictor] + ([projector] if projector else []) + ([con_head] if con_head else [])
    opt = torch.optim.AdamW(param_groups(online), lr=peak_lr, betas=(0.9, 0.999))
    reg_fn = REGULARIZERS[args.reg]

    start_epoch, step = 0, 0
    resume = args.resume
    if resume == "auto":
        resume = os.path.join(args.out, "last.pth") if os.path.exists(os.path.join(args.out, "last.pth")) else ""
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        encoder.load_state_dict(ck["encoder"]); predictor.load_state_dict(ck["predictor"])
        target_encoder.load_state_dict(ck["target_encoder"]); opt.load_state_dict(ck["opt"])
        if projector:
            projector.load_state_dict(ck["projector"]); target_projector.load_state_dict(ck["target_projector"])
        if aux_teacher is not None:
            aux_teacher.load_state_dict(ck["aux_teacher"])
        if con_head is not None:
            con_head.load_state_dict(ck["con_head"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        log(f"[resume] {resume} -> epoch {start_epoch}, step {step}")

    if is_main:
        json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)

    def save(epoch, tag, full=True):
        if not is_main:
            return
        # EMA target encoder = the representation used downstream; always cheap to keep
        torch.save(target_encoder.backbone_state_dict(), os.path.join(args.out, f"backbone_{tag}.pth"))
        if not full:  # periodic epochs: backbone only (optimizer state is ~6x larger and never reused)
            return
        ck = {"encoder": encoder.state_dict(), "predictor": predictor.state_dict(),
              "target_encoder": target_encoder.state_dict(), "opt": opt.state_dict(),
              "epoch": epoch, "step": step, "args": vars(args)}
        if projector:
            ck["projector"] = projector.state_dict(); ck["target_projector"] = target_projector.state_dict()
        if aux_teacher is not None:
            ck["aux_teacher"] = aux_teacher.state_dict()
        if con_head is not None:
            ck["con_head"] = con_head.state_dict()
        tmp = os.path.join(args.out, f".{tag}.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, os.path.join(args.out, f"{tag}.pth"))

    # ---------------- train ----------------
    ret_layers = args.target_layers if args.target == "multilayer" else 0
    norm_mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1)
    norm_std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)

    def con_views(imgs):
        """d20: one independent view of every version of every image for the contrast -- random resized crop of the
        shared crop + flip + colour jitter / grayscale / blur, drawn per image and per version -- so the versions of
        an image no longer agree pixel for pixel (d19's shortcut). Optionally a random subset of patch tokens."""
        with torch.no_grad():
            u = imgs.transpose(0, 1).flatten(0, 1).float() / 255.0          # (K*B, 3, H, W), version-major
            u = photometric_gpu(rrc_flip_gpu(u, tuple(args.mv_nce_scale)))
            views = ((u - norm_mean) / norm_std).to(torch.bfloat16).view(imgs.shape[1], imgs.shape[0], *u.shape[1:])
            keep = None
            if args.mv_nce_keep:
                keep = torch.rand(u.shape[0], encoder.num_patches, device=dev).argsort(1)[:, :args.mv_nce_keep]
                keep = keep.sort(1).values.view(imgs.shape[1], imgs.shape[0], -1)
        return views, keep

    def mv_step(imgs, ctx_idx, tgt_idx):
        """d8: imgs (B, K, 3, H, W) uint8 = [real, regenerations...]. The target encoder sees the real image; each
        version in turn is the context for those targets, with the same masks. One forward/backward per version keeps
        memory at the d4 level; gradients accumulate and DDP all-reduces once, with the last version's backward."""
        x = ((imgs.float() / 255.0 - norm_mean.unsqueeze(1)) / norm_std.unsqueeze(1)).transpose(0, 1).contiguous()
        Kv, B = x.shape[:2]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            h = target_encoder(x[0], return_layers=ret_layers)
        h = F.layer_norm(h.float(), (h.shape[-1],))
        D, T, Kt = h.shape[-1], tgt_idx.shape[1], tgt_idx.shape[2]
        h_t = torch.gather(h, 1, tgt_idx.reshape(B, T * Kt).unsqueeze(-1).expand(-1, -1, D)).reshape(B * T, Kt, D)
        c_r, t_r = ctx_idx.repeat_interleave(T, dim=0), tgt_idx.reshape(B * T, Kt)
        zero = torch.zeros((), device=dev)
        tot, reg_m, nce_m, acc_m = zero.clone(), zero.clone(), zero.clone(), zero.clone()
        ver = torch.zeros(Kv, device=dev)
        opt.zero_grad(set_to_none=True)
        g_e = None
        if args.mv_nce_aug:   # d20: the contrast on its own views, gradient-cached (no-graph embeddings -> loss ->
            # gradient w.r.t. the embeddings -> one re-embedding + backward per version). These backward passes go
            # through the raw encoder, not enc_ddp, so they only accumulate locally; the last version's synced JEPA
            # backward below all-reduces them with everything else. con_head is outside DDP: averaged by hand.
            views, keep = con_views(imgs)

            def con_embed(v):
                f = encoder(views[v], keep[v] if keep is not None else None).float().mean(1)
                return F.normalize((con_head(f) if con_head is not None else f).float(), dim=-1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                e = torch.stack([con_embed(v) for v in range(Kv)], 1)
            e.requires_grad_(True)
            c_loss, c_acc = version_nce(e, args.mv_nce_tau)
            g_c, = torch.autograd.grad(c_loss, e)
            for v in range(Kv):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    s_v = (con_embed(v) * g_c[:, v]).sum()
                (args.mv_nce * s_v).backward()
            if con_head is not None and world > 1:
                for p_ in con_head.parameters():
                    dist.all_reduce(p_.grad)
                    p_.grad /= world
            tot += args.mv_nce * c_loss.detach()
            nce_m, acc_m = c_loss.detach(), c_acc
        elif args.mv_nce:   # d19, gradient caching: embed every version without a graph, take the contrastive loss
            # and its gradient w.r.t. the embeddings, then let each version's own backward below carry that gradient
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                e = torch.stack([encoder(x[v], ctx_idx, distract=args.distract).float().mean(1) for v in range(Kv)], 1)
            e = F.normalize(e, dim=-1).requires_grad_(True)
            c_loss, c_acc = version_nce(e, args.mv_nce_tau)
            g_e, = torch.autograd.grad(c_loss, e)
            tot += args.mv_nce * c_loss.detach()
            nce_m, acc_m = c_loss.detach(), c_acc
        for v in range(Kv):
            with contextlib.ExitStack() as st:
                if world > 1 and v < Kv - 1:   # accumulate locally; all-reduce with the last version's backward
                    st.enter_context(enc_ddp.no_sync())
                    st.enter_context(pred_ddp.no_sync())
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = enc_ddp(x[v], ctx_idx, distract=args.distract)
                    pred = pred_ddp(z.repeat_interleave(T, dim=0), c_r, t_r)
                l_v = F.smooth_l1_loss(pred.float(), h_t)
                r_v = reg_fn(z.float().mean(1)) if reg_fn is not None else zero
                n_v, a_v = block_nce(pred, h_t, B, T, args.nce_tau) if args.nce else (zero, zero)
                total = l_v + args.reg_weight * r_v + args.nce * n_v
                surrogate = (F.normalize(z.float().mean(1), dim=-1) * g_e[:, v]).sum() if g_e is not None else zero
                (total / Kv + args.mv_nce * surrogate).backward()
            ver[v] = l_v.detach()
            tot += total.detach() / Kv
            reg_m += r_v.detach() / Kv
            if args.nce:
                nce_m += n_v.detach() / Kv
                acc_m += a_v / Kv
        return tot, reg_m, nce_m, z.detach(), h_t, ver, acc_m

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        if isinstance(sampler, CurriculumSampler):
            log(f"[curriculum] epoch {epoch}: level mix " + " ".join(f"{p_:.2f}" for p_ in sampler.probs().tolist()))
        encoder.train(); predictor.train(); target_encoder.train()
        t_epoch = t0 = time.time()
        meters = {"loss": 0.0, "reg": 0.0, "extra": 0.0, "ess": 0.0, "wmax": 0.0, "n": 0, "nc": 0, "nt": 0,
                  "err_mean": 0.0, "err_best": 0.0, "gap": 0.0, "div": 0.0, "kl": 0.0, "adv_abs": 0.0, "nce_acc": 0.0}
        mv_loss = torch.zeros(len(mv_names), device=dev) if args.mv else None   # d8: per-version loss
        src_loss = torch.zeros(4, device=dev)   # d-series: [sum real, n real, sum synth, n synth] of per-image loss
        for it, (imgs, ctx_idx, tgt_idx, src) in enumerate(loader):
            lr = lr_at(step, warmup_steps, total_steps, peak_lr, args.min_lr)
            wd = cosine(step, total_steps, args.wd[0], args.wd[1])
            for g in opt.param_groups:
                g["lr"] = lr
                if g.get("decay"):
                    g["weight_decay"] = wd
            m = cosine(step, total_steps, args.ema[0], args.ema[1])

            imgs = imgs.to(dev, non_blocking=True)
            ctx_idx = ctx_idx.to(dev, non_blocking=True)
            tgt_idx = tgt_idx.to(dev, non_blocking=True)
            if args.mv:   # d8: all versions of each image, one backward pass each (inside mv_step)
                loss, reg, extra, z, h_t, ver, acc = mv_step(imgs, ctx_idx, tgt_idx)
                mv_loss += ver
                meters["nce_acc"] += float(acc)
            else:
                # two-view: the target encoder sees the clean view, the context encoder a photometrically augmented one
                if args.two_view and args.aug == "gpu":
                    imgs_t = (imgs - norm_mean) / norm_std
                    imgs_c = (photometric_gpu(imgs) - norm_mean) / norm_std
                elif args.two_view or args.synth_pairs or args.sdedit_prob:   # w2 (cpu aug) / d2, d4 pairs: [target, context]
                    imgs_t, imgs_c = imgs[:, 0], imgs[:, 1]
                else:
                    imgs_t = imgs_c = imgs
                B = imgs_t.shape[0]

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    with torch.no_grad():
                        h = target_encoder(imgs_t, return_layers=ret_layers)      # (B, N, D) full-image targets
                        if target_projector is not None:
                            h = target_projector(h)
                        h = F.layer_norm(h.float(), (h.shape[-1],))
                        h_aux = F.layer_norm(aux_teacher(imgs_t).float(), (h.shape[-1],)) if aux_teacher is not None else None
                    D = h.shape[-1]
                    z = enc_ddp(imgs_c, ctx_idx, distract=args.distract)          # (B, Nc, D) context tokens only
                    if proj_fwd is not None:
                        z = proj_fwd(z)
                    if args.pred == "independent":
                        T, Kt = tgt_idx.shape[1], tgt_idx.shape[2]
                        flat = tgt_idx.reshape(B, T * Kt)
                        h_t = torch.gather(h, 1, flat.unsqueeze(-1).expand(-1, -1, D)).reshape(B * T, Kt, D)
                        z_r = z.repeat_interleave(T, dim=0)
                        c_r = ctx_idx.repeat_interleave(T, dim=0)
                        t_r = tgt_idx.reshape(B * T, Kt)
                        sg = None
                        if args.sgrpo:   # s-series: G hypotheses per block, codes drawn by the learned sampler
                            pred, sg_logp, sg_kl, _ = pred_ddp(z_r, c_r, t_r, n_hyp=args.sgrpo)   # (B*T, G, Kt, D)
                            sg = (sg_logp, sg_kl)
                        else:
                            pred = pred_ddp(z_r, c_r, t_r)                        # (B*T, Kt, D * n_heads)
                        pred2 = None
                        if args.rollout:  # n2: other blocks' predictions (with gradient) join the context
                            oi = others_index(T, dev)
                            other_p = pred.reshape(B, T, Kt, D)[:, oi].reshape(B * T, (T - 1) * Kt, D)
                            other_i = tgt_idx[:, oi].reshape(B * T, (T - 1) * Kt)
                            pred2 = pred_ddp(torch.cat([z_r, other_p.to(z_r.dtype)], 1), torch.cat([c_r, other_i], 1), t_r)
                    else:
                        h_t = torch.gather(h, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, D))
                        pred = pred_ddp(z, ctx_idx, tgt_idx)
                extra = torch.zeros((), device=dev)
                grpo_alpha = 0.0
                sg_pg = 0.0
                if args.sgrpo:
                    sg_pg = args.sg_pg * min(1.0, step / sg_warm_steps)
                    loss, extra, sg_stats = sgrpo_loss(pred.float(), sg[0], sg[1], h_t, eta=args.sg_eta, pg=sg_pg,
                                                       kl_coef=args.sg_kl, clip=args.sg_clip)
                    for k_, v_ in sg_stats.items():
                        meters[k_] += v_
                elif args.pred == "independent" and (args.saliency or args.rollout or args.relational or aux_teacher is not None
                                                   or args.grpo != "off"):
                    w = torch.gather(saliency_weights(h), 1, flat).reshape(B * T, Kt) if args.saliency else None
                    p_main = pred[..., :D].float()
                    if args.grpo != "off":  # GRPO-style: upweight targets predicted worse than the rest of their group
                        grpo_alpha = args.grpo_alpha * min(1.0, step / grpo_warm_steps)
                        wg = grpo_weights(per_token_error(p_main, h_t), B, T, args.grpo, args.grpo_form, grpo_alpha,
                                          args.grpo_clip, args.grpo_wmin)
                        w = wg if w is None else w * wg
                        ess, wmax = weight_stats(wg)
                        meters["ess"] += ess; meters["wmax"] = max(meters["wmax"], wmax)
                    loss = weighted_smooth_l1(p_main, h_t, w)
                    if aux_teacher is not None:   # n5: second half of the prediction regresses the slow teacher
                        h_ta = torch.gather(h_aux, 1, flat.unsqueeze(-1).expand(-1, -1, D)).reshape(B * T, Kt, D)
                        extra = weighted_smooth_l1(pred[..., D:].float(), h_ta, w)
                        loss = 0.5 * (loss + extra)
                    if pred2 is not None:         # n2: rolled-out prediction
                        extra = weighted_smooth_l1(pred2.float(), h_t, w)
                        loss = 0.5 * (loss + extra)
                    if args.relational:           # n4: match the teacher's target->context similarity distribution
                        h_c = torch.gather(h, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, D)).repeat_interleave(T, dim=0)
                        extra = relational_loss(p_main, h_t, h_c, args.rel_tau)
                        loss = loss + args.relational * extra
                else:
                    loss = F.smooth_l1_loss(pred.float(), h_t)
                if args.nce:   # d9: own target block vs. the other images' blocks
                    extra, acc = block_nce(pred, h_t, B, T, args.nce_tau, gather=args.nce_global)
                    loss = loss + args.nce * extra
                    meters["nce_acc"] += float(acc)
                if (args.synth_ratio or args.sdedit_prob) and args.pred == "independent" and not args.sgrpo:
                    with torch.no_grad():   # per-image loss split by source, logging only
                        per = F.smooth_l1_loss(pred[..., :D].float(), h_t, reduction="none").mean((-1, -2)).view(B, -1).mean(1)
                        s_ = src.to(dev, non_blocking=True).float()
                        src_loss += torch.stack([(per * (1 - s_)).sum(), (1 - s_).sum(), (per * s_).sum(), s_.sum()])
                reg = torch.zeros((), device=dev)
                if reg_fn is not None:
                    reg = reg_fn(z.float().mean(1))                               # pooled context embedding per image
                    loss = loss + args.reg_weight * reg

            if not args.mv:   # d8 already ran its backward passes
                opt.zero_grad(set_to_none=True)
                loss.backward()
            opt.step()
            ema_update(target_encoder, encoder, m)
            if projector:
                ema_update(target_projector, projector, m)
            if aux_teacher is not None:
                ema_update(aux_teacher, encoder, cosine(step, total_steps, args.aux_ema, 1.0))
            step += 1

            meters["loss"] += loss.item(); meters["reg"] += float(reg); meters["extra"] += float(extra); meters["n"] += 1
            meters["nc"] += ctx_idx.shape[1]; meters["nt"] += int(tgt_idx[0].numel())
            if it % args.print_freq == 0 or it == steps_per_epoch - 1:
                with torch.no_grad():
                    z_std = F.normalize(z.float().flatten(0, 1), dim=-1).std(0).mean().item()
                    h_std = h_t.float().flatten(0, 1).std(0).mean().item()
                ips = (it + 1) * total_bs / max(time.time() - t0, 1e-6)
                log(f"ep {epoch:03d} [{it:5d}/{steps_per_epoch}] loss {loss.item():.4f} (avg {meters['loss']/meters['n']:.4f}) "
                    f"reg {meters['reg']/meters['n']:.4f} extra {meters['extra']/meters['n']:.4f} lr {lr:.2e} wd {wd:.3f} ema {m:.5f} | z_std {z_std:.4f} "
                    f"h_std {h_std:.3f} | ctx {meters['nc']/meters['n']:.0f} tgt {meters['nt']/meters['n']:.0f} tok "
                    + (f"| grpo a {grpo_alpha:.2f} ess {meters['ess']/meters['n']:.3f} wmax {meters['wmax']:.2f} " if args.grpo != "off" else "")
                    + (f"| sg pg {sg_pg:.3f} err {meters['err_mean']/meters['n']:.4f} best {meters['err_best']/meters['n']:.4f} "
                       f"gap {meters['gap']/meters['n']:.3f} div {meters['div']/meters['n']:.3f} kl {meters['kl']/meters['n']:.3f} "
                       f"|A| {meters['adv_abs']/meters['n']:.2f} " if args.sgrpo else "")
                    + (("| plain {:.4f} pair {:.4f} " if args.sdedit_prob else "| real {:.4f} synth {:.4f} ").format(
                        *(lambda v: (v[0] / max(v[1], 1), v[2] / max(v[3], 1)))(src_loss.tolist()))
                       if args.synth_ratio or args.sdedit_prob else "")
                    + ("| " + " ".join(f"{n_} {v_:.4f}" for n_, v_ in zip(mv_names, (mv_loss / meters["n"]).tolist()))
                       + " " if args.mv else "")
                    + (f"| nce acc {meters['nce_acc'] / meters['n']:.3f} " if args.nce or args.mv_nce else "")
                    + f"| {ips:.0f} img/s | mem {torch.cuda.max_memory_allocated()/2**30:.1f}G")
            if args.max_steps and step >= args.max_steps:
                break

        log(f"ep {epoch:03d} done in {(time.time()-t_epoch)/60:.1f} min | avg loss {meters['loss']/max(meters['n'],1):.4f}")
        save(epoch, "last")
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs:
            save(epoch, f"ep{epoch:03d}", full=args.keep_full_ckpts)
        if args.max_steps and step >= args.max_steps:
            break

    if is_main:
        open(os.path.join(args.out, ".done"), "w").write(str(step))
    log("[train] finished")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
