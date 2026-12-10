"""I-JEPA pretraining of a ResNet encoder on ImageNet-1k (DDP, bf16).

Launch:  torchrun --nproc_per_node=4 ijepa/train_ijepa.py --data /dataset/imagenet/train --out logs/ijepa_r50
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ijepa.data import ImageListDataset, MultiBlockMaskCollator, list_imagefolder, pretrain_transform  # noqa: E402
from ijepa.models import Predictor, ResNetEncoder, cells_to_pixel_mask, ema_update  # noqa: E402


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/dataset/imagenet/train")
    p.add_argument("--out", default="logs/ijepa_r50")
    p.add_argument("--arch", default="resnet50")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bs", type=int, default=512, help="per-GPU batch size")
    p.add_argument("--lr", type=float, default=1.5e-3, help="peak lr at total batch 2048 (scaled linearly)")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--warmup", type=float, default=10, help="warmup epochs")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--ema", type=float, nargs=2, default=(0.996, 1.0), help="EMA momentum start/end (cosine)")
    p.add_argument("--clip", type=float, default=0.0, help="grad-norm clip (0 = off)")
    p.add_argument("--pred-dim", type=int, default=384)
    p.add_argument("--pred-depth", type=int, default=6)
    p.add_argument("--pred-heads", type=int, default=6)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--crop-scale", type=float, nargs=2, default=(0.3, 1.0))
    p.add_argument("--num-targets", type=int, default=4)
    p.add_argument("--target-scale", type=float, nargs=2, default=(0.15, 0.2))
    p.add_argument("--context-scale", type=float, nargs=2, default=(0.85, 1.0))
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--draft", type=int, default=0, help="PIL JPEG draft size (0 = off)")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", default="", help="checkpoint path ('auto' = <out>/last.pth if present)")
    p.add_argument("--keep-full-ckpts", action="store_true",
                   help="also keep full optimizer state at periodic epochs (default: EMA backbone only)")
    p.add_argument("--save-every", type=int, default=10, help="keep a numbered checkpoint every N epochs")
    p.add_argument("--print-freq", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cache-dir", default="logs/cache")
    p.add_argument("--max-steps", type=int, default=0, help="debug: stop after N optimizer steps")
    p.add_argument("--limit-samples", type=int, default=0, help="debug: use only the first N samples")
    return p.parse_args()


def setup_dist():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    return rank, world, local


def cosine(step, total, start, end):
    t = min(max(step / max(total, 1), 0.0), 1.0)
    return end + (start - end) * 0.5 * (1 + math.cos(math.pi * t))


def lr_at(step, warmup_steps, total_steps, peak, min_lr):
    if step < warmup_steps:
        return peak * (step + 1) / warmup_steps
    return cosine(step - warmup_steps, total_steps - warmup_steps, peak, min_lr)


def param_groups(modules, wd):
    decay, no_decay = [], []
    for m in modules:
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if p.ndim <= 1 or n.endswith("mask_token") else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def main():
    args = get_args()
    rank, world, local = setup_dist()
    is_main = rank == 0
    torch.manual_seed(args.seed + rank)
    torch.backends.cudnn.benchmark = True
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

    # ---------------- data ----------------
    samples, classes = list_imagefolder(args.data, cache_dir=args.cache_dir)
    if args.limit_samples:
        samples = samples[: args.limit_samples]
    grid = args.size // 32
    ds = ImageListDataset(samples, pretrain_transform(args.size, tuple(args.crop_scale)), draft_size=args.draft or None)
    sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
    collator = MultiBlockMaskCollator(grid=grid, num_targets=args.num_targets, target_scale=tuple(args.target_scale),
                                      context_scale=tuple(args.context_scale))
    loader = DataLoader(ds, batch_size=args.bs, sampler=sampler, num_workers=args.workers, pin_memory=True,
                        drop_last=True, collate_fn=collator, persistent_workers=args.workers > 0, prefetch_factor=4)
    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(args.warmup * steps_per_epoch)
    total_bs = args.bs * world
    peak_lr = args.lr * total_bs / 2048
    log(f"[data] {len(samples)} images, {len(classes)} classes | grid {grid}x{grid} | steps/epoch {steps_per_epoch} "
        f"| total bs {total_bs} | peak lr {peak_lr:.2e}")

    # ---------------- model ----------------
    encoder = ResNetEncoder(args.arch).to(dev).to(memory_format=torch.channels_last)
    predictor = Predictor(encoder.embed_dim, args.pred_dim, args.pred_depth, args.pred_heads, grid).to(dev)
    enc_ddp = DDP(encoder, device_ids=[local]) if world > 1 else encoder
    pred_ddp = DDP(predictor, device_ids=[local]) if world > 1 else predictor
    target_encoder = copy.deepcopy(encoder)  # after DDP construction -> params identical on all ranks
    for p in target_encoder.parameters():
        p.requires_grad_(False)
    n_enc = sum(p.numel() for p in encoder.parameters()) / 1e6
    n_pred = sum(p.numel() for p in predictor.parameters()) / 1e6
    log(f"[model] {args.arch} encoder {n_enc:.1f}M params | predictor {n_pred:.1f}M params (dim {args.pred_dim}, depth {args.pred_depth})")

    opt = torch.optim.AdamW(param_groups([encoder, predictor], args.wd), lr=peak_lr, betas=(0.9, 0.999))

    start_epoch, step = 0, 0
    resume = args.resume
    if resume == "auto":
        resume = os.path.join(args.out, "last.pth") if os.path.exists(os.path.join(args.out, "last.pth")) else ""
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        encoder.load_state_dict(ck["encoder"])
        predictor.load_state_dict(ck["predictor"])
        target_encoder.load_state_dict(ck["target_encoder"])
        opt.load_state_dict(ck["opt"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        log(f"[resume] {resume} -> epoch {start_epoch}, step {step}")

    enc_fwd = torch.compile(enc_ddp) if args.compile else enc_ddp
    pred_fwd = torch.compile(pred_ddp) if args.compile else pred_ddp
    tgt_fwd = torch.compile(target_encoder) if args.compile else target_encoder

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
        tmp = os.path.join(args.out, f".{tag}.tmp")
        torch.save(ck, tmp)
        os.replace(tmp, os.path.join(args.out, f"{tag}.pth"))

    # ---------------- train ----------------
    log(f"[train] epochs {start_epoch}..{args.epochs - 1} | warmup {warmup_steps} steps | ema {args.ema}")
    done = False
    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        encoder.train(); predictor.train(); target_encoder.train()  # target BN uses batch stats of full images
        t_epoch = time.time()
        t0 = time.time()
        meters = {"loss": 0.0, "n": 0}
        for it, (imgs, ctx, tgt, _) in enumerate(loader):
            lr = lr_at(step, warmup_steps, total_steps, peak_lr, args.min_lr)
            for g in opt.param_groups:
                g["lr"] = lr
            m = cosine(step, total_steps, args.ema[0], args.ema[1])

            imgs = imgs.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            ctx = ctx.to(dev, non_blocking=True)
            tgt = tgt.to(dev, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    h = tgt_fwd(imgs)  # (B,N,C) target features from the full image
                    h = F.layer_norm(h.float(), (h.shape[-1],))
                masked = imgs * cells_to_pixel_mask(ctx, grid, args.size).to(imgs.dtype)
                z = enc_fwd(masked)  # context tokens (non-context cells zeroed in the input)
                pred = pred_fwd(z, ctx, tgt)
            loss = F.smooth_l1_loss(pred.float()[tgt], h[tgt])

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), args.clip)
            opt.step()
            ema_update(target_encoder, encoder, m)
            step += 1

            meters["loss"] += loss.item(); meters["n"] += 1
            if it % args.print_freq == 0 or it == steps_per_epoch - 1:
                with torch.no_grad():  # collapse indicators: std across tokens of normalised features
                    z_std = F.normalize(z.float().flatten(0, 1), dim=-1).std(0).mean().item()
                    h_std = h[tgt].std(0).mean().item()
                    p_std = pred.float()[tgt].std(0).mean().item()
                dt = time.time() - t0
                ips = (it + 1) * total_bs / max(dt, 1e-6)
                log(f"ep {epoch:03d} [{it:5d}/{steps_per_epoch}] loss {loss.item():.4f} (avg {meters['loss']/meters['n']:.4f}) "
                    f"lr {lr:.2e} ema {m:.5f} | z_std {z_std:.4f} h_std {h_std:.3f} p_std {p_std:.3f} "
                    f"| {ips:.0f} img/s | mem {torch.cuda.max_memory_allocated()/2**30:.1f}G")
            if args.max_steps and step >= args.max_steps:
                done = True
                break

        log(f"ep {epoch:03d} done in {(time.time()-t_epoch)/60:.1f} min | avg loss {meters['loss']/max(meters['n'],1):.4f}")
        save(epoch, "last")
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == args.epochs or epoch in (0, 2):
            save(epoch, f"ep{epoch:03d}", full=args.keep_full_ckpts)
        if done:
            break

    if is_main:
        open(os.path.join(args.out, ".done"), "w").write(str(step))
    log("[train] finished")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
