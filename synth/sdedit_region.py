"""d10: regenerate only the JEPA target blocks of every real ImageNet training image (LightningDiT SDEdit inpainting).

Same pipeline as synth/sdedit_real.py (ADM center crop 256 -> VA-VAE -> normalise -> re-noise to t* -> Euler t* -> 1,
null class, no CFG -> decode), except that only the latent tokens under the image's target blocks are re-noised and
resampled; every other token stays on the real latent's own flow path and ends exactly at it (LDiTSampler.branch_region).
The blocks come from ijepa.synth_data.region_plan(idx, seed): a 16-pixel-aligned 224 crop of the 256 image (ViT
patches = latent tokens) and 4 target blocks of 6 x 6 tokens inside it, the same blocks the trainer then predicts.

Output layout = sdedit_real.py: <out>/img/<idx // 10000:03d>/<idx:07d>.jpg (full 256 image), <out>/manifest/<k:05d>.json.

    for r in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$r python -m synth.sdedit_region --rank $r --world 4 & done; wait
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image
from torch.utils.data import DataLoader

from ijepa.data import list_imagefolder
from ijepa.synth_data import REGION_BLOCK, REGION_BLOCKS, REGION_CROP, region_latent_mask, region_plan
from synth.ldit import NULL_CLASS, LDiTSampler
from synth.sdedit_real import CropDS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/dataset/imagenet/train")
    p.add_argument("--cache-dir", default="logs/cache")
    p.add_argument("--out", default="data/sdedit_region_t035")
    p.add_argument("--num", type=int, default=0, help="only the first N training images (0 = all)")
    p.add_argument("--chunk", type=int, default=500)
    p.add_argument("--steps", type=int, default=32, help="Euler steps of the full 0 -> 1 grid; t* -> 1 uses its tail")
    p.add_argument("--t-star", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=0, help="noise seed")
    p.add_argument("--plan-seed", type=int, default=0, help="region_plan seed (must match the trainer's)")
    p.add_argument("--invert", action="store_true",
                   help="d11: keep the target blocks and regenerate everything else (context side)")
    p.add_argument("--quality", type=int, default=95)
    p.add_argument("--bs", type=int, default=125, help="encode / decode batch")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--max-chunks", type=int, default=0, help="stop after this many chunks (timing runs)")
    args = p.parse_args()
    os.makedirs(os.path.join(args.out, "manifest"), exist_ok=True)
    if args.rank == 0:
        json.dump(dict(vars(args), region=dict(crop=REGION_CROP, block=REGION_BLOCK, blocks=REGION_BLOCKS)),
                  open(os.path.join(args.out, "gen_args.json"), "w"), indent=1)

    samples, _ = list_imagefolder(args.data, cache_dir=args.cache_dir)
    num = args.num or len(samples)
    n_chunks = (num + args.chunk - 1) // args.chunk
    mine = [k for k in range(n_chunks) if k % args.world == args.rank
            and not os.path.exists(os.path.join(args.out, "manifest", f"{k:05d}.json"))]
    if args.max_chunks:
        mine = mine[:args.max_chunks]
    print(f"[region] rank {args.rank}/{args.world}: {len(mine)} chunks to do of {n_chunks} ({num} images, "
          f"t* {args.t_star}, {args.steps}-step grid, unconditional, {REGION_BLOCKS} blocks of {REGION_BLOCK}^2 tokens"
          f"{', blocks kept / rest regenerated' if args.invert else ''})",
          flush=True)
    batches = [list(range(k * args.chunk, min((k + 1) * args.chunk, num))) for k in mine]
    loader = DataLoader(CropDS(samples), batch_sampler=batches, num_workers=args.workers, prefetch_factor=2)

    torch.backends.cuda.matmul.allow_tf32 = True
    S = LDiTSampler("cuda", cfg=1.0, steps=args.steps)
    pool = ThreadPoolExecutor(8)
    data_root = os.path.abspath(args.data)
    t_start, done, cover = time.time(), 0, 0.0

    def save(arr, path):
        Image.fromarray(arr).save(path, quality=args.quality)

    for k, (idx, imgs) in zip(mine, loader):
        assert int(idx[0]) == k * args.chunk
        x = imgs.to(S.dev, non_blocking=True).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = torch.cat([S.vae.encode(x[j:j + args.bs]).mode().float() for j in range(0, len(x), args.bs)])
        z = (z - S.lat_mean) / S.lat_std
        mask = torch.stack([region_latent_mask(region_plan(int(i), args.plan_seed)) for i in idx])[:, None].to(S.dev)
        if args.invert:
            mask = ~mask
        cover += float(mask.float().mean()) * len(idx)
        g = torch.Generator(device=S.dev).manual_seed(args.seed * 1_000_003 + k)
        xb = S.branch_region(z, mask, torch.full((len(z),), NULL_CLASS, device=S.dev), args.t_star, g)
        futs = []
        for j0 in range(0, len(xb), args.bs):
            out = S.decode(xb[j0:j0 + args.bs]).numpy()
            for j in range(len(out)):
                i = int(idx[j0 + j])
                d = os.path.join(args.out, "img", f"{i // 10000:03d}")
                os.makedirs(d, exist_ok=True)
                futs.append(pool.submit(save, out[j], os.path.join(d, f"{i:07d}.jpg")))
        for f in futs:
            f.result()
        man = os.path.join(args.out, "manifest", f"{k:05d}.json")
        json.dump([[int(i), os.path.relpath(samples[int(i)][0], data_root)] for i in idx], open(man + ".tmp", "w"))
        os.replace(man + ".tmp", man)
        done += len(idx)
        el = time.time() - t_start
        print(f"[region] rank {args.rank} chunk {k} done | {done} imgs in {el/60:.1f} min | {done/el:.1f} img/s | "
              f"regenerated tokens {100 * cover / done:.1f}%", flush=True)
    print(f"[region] rank {args.rank} finished", flush=True)


if __name__ == "__main__":
    main()
