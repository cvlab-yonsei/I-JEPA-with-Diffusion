"""Generate a synthetic ImageNet-256 pool with LightningDiT-XL/1 + VA-VAE, as sibling pairs.

Image idx has class idx % 1000 (balanced pool). For each idx we save
    <out>/img/<idx // 10000:03d>/<idx:07d>_a.jpg   a full sample (class-conditional, CFG)
    <out>/img/<idx // 10000:03d>/<idx:07d>_b.jpg   its sibling: a re-noised to t* and integrated back with fresh noise
Work is split into chunks of --chunk consecutive indices; process `rank` of `world` takes chunks k with k % world == rank.
A chunk is finished when <out>/manifest/<k:05d>.json exists (written last), so re-running resumes.

Launch one process per GPU:  for r in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$r python -m synth.generate --rank $r --world 4 ...; done
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image

from synth.ldit import LDiTSampler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/home/data_sb/starlab-selfsupervised/data/synth_ldit")
    p.add_argument("--num", type=int, default=640_000)
    p.add_argument("--chunk", type=int, default=250)
    p.add_argument("--steps", type=int, default=250)
    p.add_argument("--t-star", type=float, default=0.5)
    p.add_argument("--cfg", type=float, default=6.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--quality", type=int, default=95)
    p.add_argument("--decode-bs", type=int, default=125)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--max-chunks", type=int, default=0, help="stop after this many chunks (timing runs)")
    args = p.parse_args()
    os.makedirs(os.path.join(args.out, "manifest"), exist_ok=True)
    if args.rank == 0:
        json.dump(vars(args), open(os.path.join(args.out, "gen_args.json"), "w"), indent=1)

    torch.backends.cuda.matmul.allow_tf32 = True
    S = LDiTSampler("cuda", cfg=args.cfg, steps=args.steps)
    pool = ThreadPoolExecutor(8)
    n_chunks = (args.num + args.chunk - 1) // args.chunk
    mine = [k for k in range(n_chunks) if k % args.world == args.rank
            and not os.path.exists(os.path.join(args.out, "manifest", f"{k:05d}.json"))]
    print(f"[gen] rank {args.rank}/{args.world}: {len(mine)} chunks to do of {n_chunks}", flush=True)
    t_start, done = time.time(), 0

    def save(arr, path):
        Image.fromarray(arr).save(path, quality=args.quality)

    for ci, k in enumerate(mine):
        if args.max_chunks and ci >= args.max_chunks:
            break
        idx = torch.arange(k * args.chunk, min((k + 1) * args.chunk, args.num))
        y = (idx % 1000).to(S.dev)
        g = torch.Generator(device=S.dev).manual_seed(args.seed * 1_000_003 + k)
        xa = S.sample(y, g)
        xb = S.branch(xa, y, args.t_star, g)
        futs = []
        for j0 in range(0, len(idx), args.decode_bs):
            ia, ib = S.decode(xa[j0:j0 + args.decode_bs]).numpy(), S.decode(xb[j0:j0 + args.decode_bs]).numpy()
            for j in range(len(ia)):
                i = int(idx[j0 + j])
                d = os.path.join(args.out, "img", f"{i // 10000:03d}")
                os.makedirs(d, exist_ok=True)
                futs.append(pool.submit(save, ia[j], os.path.join(d, f"{i:07d}_a.jpg")))
                futs.append(pool.submit(save, ib[j], os.path.join(d, f"{i:07d}_b.jpg")))
        for f in futs:
            f.result()
        man = os.path.join(args.out, "manifest", f"{k:05d}.json")
        json.dump([[int(i), int(i) % 1000] for i in idx], open(man + ".tmp", "w"))
        os.replace(man + ".tmp", man)
        done += len(idx)
        el = time.time() - t_start
        print(f"[gen] rank {args.rank} chunk {k} done | {done} imgs in {el/60:.1f} min | {done/el:.2f} pairs/s", flush=True)
    print(f"[gen] rank {args.rank} finished", flush=True)


if __name__ == "__main__":
    main()
