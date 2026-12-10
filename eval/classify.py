"""ImageNet-100 classification from an I-JEPA backbone (DDP, bf16).

--mode linear    frozen backbone (eval-mode BN), BN(no affine)+Linear head trained with SGD + augmentation
--mode finetune  all layers trained, initialised from --ckpt
--mode scratch   all layers trained from random init (reference baseline)

torchrun --nproc_per_node=4 eval/classify.py --mode linear --ckpt logs/ijepa_r50/last.pth --out results/linear
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.common import (accuracy, eval_transform, in100_samples, is_vit, load_backbone, load_in100_wnids,  # noqa: E402
                         make_loader, setup_dist, train_transform, write_result)


def vit_layer_id(name, num_layers):
    """Layer index for layer-wise lr decay on a timm ViT: embeddings -> 0, blocks.i -> i+1, norm/head -> num_layers+1."""
    if name.startswith(("backbone.patch_embed", "backbone.pos_embed", "backbone.cls_token")):
        return 0
    if name.startswith("backbone.blocks."):
        return int(name.split(".")[2]) + 1
    return num_layers + 1


def build_param_groups(model, wd, layer_decay):
    """No weight decay for 1-D params; layer-wise lr scaling (ViT) via a per-group 'lr_scale'."""
    num_layers = len(model.backbone.blocks) if hasattr(model.backbone, "blocks") else 0
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        decay = p.ndim > 1 and not n.endswith(("pos_embed", "cls_token"))
        scale = layer_decay ** (num_layers + 1 - vit_layer_id(n, num_layers)) if (layer_decay < 1.0 and num_layers) else 1.0
        key = (decay, scale)
        groups.setdefault(key, {"params": [], "weight_decay": wd if decay else 0.0, "lr_scale": scale})["params"].append(p)
    return list(groups.values())


class Classifier(nn.Module):
    def __init__(self, backbone, num_classes, linear_probe):
        super().__init__()
        self.backbone = backbone
        self.linear_probe = linear_probe
        dim = backbone.num_features
        if linear_probe:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.head = nn.Sequential(nn.BatchNorm1d(dim, affine=False), nn.Linear(dim, num_classes))
        else:
            self.head = nn.Linear(dim, num_classes)
        nn.init.normal_(self.head[-1].weight if linear_probe else self.head.weight, std=0.01)
        nn.init.zeros_(self.head[-1].bias if linear_probe else self.head.bias)

    def train(self, mode=True):
        super().train(mode)
        if self.linear_probe:
            self.backbone.eval()  # frozen BN statistics
        return self

    def forward(self, x):
        if self.linear_probe:
            with torch.no_grad():
                f = self.backbone(x)
            return self.head(f.detach())
        return self.head(self.backbone(x))


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["linear", "finetune", "scratch"], required=True)
    p.add_argument("--ckpt", default="")
    p.add_argument("--key", default="target_encoder")
    p.add_argument("--arch", default="resnet50")
    p.add_argument("--train-root", default="/dataset/imagenet/train")
    p.add_argument("--val-root", default="/dataset/imagenet/val")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--bs", type=int, default=None, help="per-GPU batch size")
    p.add_argument("--lr", type=float, default=None, help="peak lr at total batch 256 (scaled linearly)")
    p.add_argument("--wd", type=float, default=None)
    p.add_argument("--warmup", type=float, default=None, help="warmup epochs")
    p.add_argument("--label-smoothing", type=float, default=None)
    p.add_argument("--opt", choices=["sgd", "adamw"], default=None)
    p.add_argument("--drop-path", type=float, default=None, help="stochastic depth (ViT only)")
    p.add_argument("--layer-decay", type=float, default=None, help="layer-wise lr decay (ViT only, 1 = off)")
    p.add_argument("--train-frac", type=float, default=1.0, help="stratified fraction of IN-100 train to use (low-data regime)")
    p.add_argument("--subset-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--print-freq", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=0, help="debug")
    p.add_argument("--save-best", action="store_true", help="write best.pth (off by default; the numbers go to result.json)")
    a = p.parse_args()
    # defaults per mode and backbone family (bs is per GPU; lr is for total batch 256)
    if is_vit(a.arch):
        defaults = {  # MAE/I-JEPA-style fine-tuning: AdamW + layer-wise lr decay + stochastic depth
            "linear":   dict(epochs=50, bs=256, lr=0.1,  wd=0.0,  warmup=0, label_smoothing=0.0, opt="sgd",   drop_path=0.0, layer_decay=1.0),
            "finetune": dict(epochs=50, bs=128, lr=5e-4, wd=0.05, warmup=5, label_smoothing=0.1, opt="adamw", drop_path=0.1, layer_decay=0.75),
            "scratch":  dict(epochs=50, bs=128, lr=5e-4, wd=0.05, warmup=5, label_smoothing=0.1, opt="adamw", drop_path=0.1, layer_decay=1.0),
        }[a.mode]
    else:
        defaults = {
            "linear":   dict(epochs=50, bs=256, lr=0.1,  wd=0.0,  warmup=0, label_smoothing=0.0, opt="sgd", drop_path=0.0, layer_decay=1.0),
            "finetune": dict(epochs=50, bs=64,  lr=0.05, wd=5e-5, warmup=3, label_smoothing=0.1, opt="sgd", drop_path=0.0, layer_decay=1.0),
            "scratch":  dict(epochs=50, bs=64,  lr=0.1,  wd=1e-4, warmup=3, label_smoothing=0.1, opt="sgd", drop_path=0.0, layer_decay=1.0),
        }[a.mode]
    for k, v in defaults.items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if a.mode == "scratch":
        a.ckpt = "scratch"
    return a


@torch.no_grad()
def evaluate(model, loader, dev, world):
    model.eval()
    stats = torch.zeros(3, device=dev)  # top1, top5, n
    for x, y in loader:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        y = y.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        t1, t5 = accuracy(logits.float(), y)
        stats += torch.tensor([t1, t5, len(y)], device=dev)
    if world > 1:
        dist.all_reduce(stats)
    return 100.0 * stats[0].item() / stats[2].item(), 100.0 * stats[1].item() / stats[2].item(), int(stats[2].item())


def main():
    a = get_args()
    rank, world, local = setup_dist()
    is_main = rank == 0
    dev = torch.device("cuda", local)
    torch.manual_seed(a.seed + rank)
    torch.backends.cudnn.benchmark = True
    os.makedirs(a.out, exist_ok=True)

    def log(*s):
        if is_main:
            msg = " ".join(str(x) for x in s)
            print(msg, flush=True)
            open(os.path.join(a.out, "train.log"), "a").write(msg + "\n")

    wnids = load_in100_wnids()
    tr, va = in100_samples(a.train_root, wnids), in100_samples(a.val_root, wnids)
    if a.train_frac < 1.0:  # stratified per-class subsample with a fixed seed (identical across ranks and runs)
        import random
        from collections import defaultdict
        rng, by_cls, sub = random.Random(a.subset_seed), defaultdict(list), []
        for path, y in tr:
            by_cls[y].append(path)
        for y in sorted(by_cls):
            paths = sorted(by_cls[y])
            rng.shuffle(paths)
            sub += [(pth, y) for pth in paths[: max(1, int(round(len(paths) * a.train_frac)))]]
        tr = sorted(sub)
    train_loader = make_loader(tr, train_transform(), a.bs, a.workers, world, rank, train=True, seed=a.seed)
    val_loader = make_loader(va, eval_transform(), 256, a.workers, world, rank, train=False)

    backbone, src = load_backbone(a.ckpt, a.arch, a.key, drop_path=a.drop_path)
    model = Classifier(backbone, len(wnids), linear_probe=(a.mode == "linear")).to(dev).to(memory_format=torch.channels_last)
    params = [p for p in model.parameters() if p.requires_grad]
    model_ddp = DDP(model, device_ids=[local]) if world > 1 else model

    total_bs = a.bs * world
    peak_lr = a.lr * total_bs / 256
    groups = build_param_groups(model, a.wd, a.layer_decay)
    if a.opt == "adamw":
        opt = torch.optim.AdamW(groups, lr=peak_lr, betas=(0.9, 0.999))
    else:
        opt = torch.optim.SGD(groups, lr=peak_lr, momentum=0.9, nesterov=True)
    steps_per_epoch = len(train_loader)
    total_steps, warmup_steps = steps_per_epoch * a.epochs, int(a.warmup * steps_per_epoch)

    def lr_at(step):
        if step < warmup_steps:
            return peak_lr * (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return peak_lr * 0.5 * (1 + math.cos(math.pi * t))

    log(f"[{a.mode}] arch {a.arch} | backbone: {src} | train {len(tr)} val {len(va)} | epochs {a.epochs} | total bs {total_bs} "
        f"| {a.opt} peak lr {peak_lr:.3g} wd {a.wd} ls {a.label_smoothing} layer_decay {a.layer_decay} drop_path {a.drop_path} "
        f"| trainable params {sum(p.numel() for p in params)/1e6:.2f}M")
    if is_main:
        json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)

    step, best = 0, {"top1": 0.0, "top5": 0.0, "epoch": -1}
    history = []
    for epoch in range(a.epochs):
        if world > 1:
            train_loader.sampler.set_epoch(epoch)
        model_ddp.train()
        t0, run_loss, n = time.time(), 0.0, 0
        for it, (x, y) in enumerate(train_loader):
            lr = lr_at(step)
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_scale", 1.0)
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model_ddp(x)
            loss = F.cross_entropy(logits.float(), y, label_smoothing=a.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            run_loss += loss.item(); n += 1
            if it % a.print_freq == 0:
                log(f"ep {epoch:03d} [{it:4d}/{steps_per_epoch}] loss {loss.item():.4f} lr {lr:.3g} "
                    f"| {(it+1)*total_bs/(time.time()-t0):.0f} img/s")
            if a.max_steps and step >= a.max_steps:
                break
        log(f"ep {epoch:03d} done in {(time.time()-t0)/60:.1f} min | train loss {run_loss/max(n,1):.4f}")
        if (epoch + 1) % a.eval_every == 0 or epoch + 1 == a.epochs or a.max_steps:
            top1, top5, nval = evaluate(model_ddp, val_loader, dev, world)
            history.append({"epoch": epoch, "top1": top1, "top5": top5})
            if top1 > best["top1"]:
                best = {"top1": top1, "top5": top5, "epoch": epoch}
                if is_main and a.save_best:
                    torch.save(model.state_dict(), os.path.join(a.out, "best.pth"))
            log(f"[eval] ep {epoch:03d} | IN-100 val ({nval} imgs) top1 {top1:.2f} top5 {top5:.2f} | best top1 {best['top1']:.2f} (ep {best['epoch']})")
        if a.max_steps and step >= a.max_steps:
            break

    if is_main:
        write_result(os.path.join(a.out, "result.json"), {
            "mode": a.mode, "arch": a.arch, "ckpt": a.ckpt, "backbone": src, "epochs": a.epochs, "total_bs": total_bs, "peak_lr": peak_lr,
            "train_frac": a.train_frac,
            "final_top1": history[-1]["top1"] if history else None, "final_top5": history[-1]["top5"] if history else None,
            "best_top1": best["top1"], "best_top5": best["top5"], "best_epoch": best["epoch"], "history": history,
            "n_train": len(tr), "n_val": len(va)})
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
