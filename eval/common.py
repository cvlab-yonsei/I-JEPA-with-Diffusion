"""Shared helpers for ImageNet-100 evaluation: class list, datasets, backbone loading, feature extraction."""
import json
import os
import sys

import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, DistributedSampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ijepa.data import ImageListDataset, eval_transform, list_imagefolder, train_transform  # noqa: E402

DEFAULT_JSON = os.path.join(ROOT, "imagenet100_classes.json")


def load_in100_wnids(path=DEFAULT_JSON):
    d = json.load(open(path))
    cls = sorted(d["classes"], key=lambda c: c["index"])
    wnids = [c["wnid"] for c in cls]
    assert wnids == sorted(wnids), "class index order must be sorted wnid order (ImageFolder convention)"
    return wnids


def in100_samples(root, wnids, cache_dir=os.path.join(ROOT, "logs/cache")):
    samples, classes = list_imagefolder(root, cache_dir=cache_dir, wnids=wnids)
    assert classes == wnids
    return samples


def setup_dist():
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0
    torch.cuda.set_device(local)
    return rank, world, local


def make_loader(samples, transform, bs, workers, world=1, rank=0, train=False, seed=0):
    ds = ImageListDataset(samples, transform)
    if world > 1:
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=train, seed=seed, drop_last=train)
        shuffle = False
    else:
        sampler, shuffle = None, train
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, sampler=sampler, num_workers=workers, pin_memory=True,
                      drop_last=train, persistent_workers=workers > 0 and train)


def is_vit(arch):
    return arch.startswith("vit")


def build_backbone(arch, drop_path=0.0, registers=0, layerscale=0.0):
    """Headless backbone exposing `.num_features`: torchvision ResNet (fc=Identity) or timm ViT (I-JEPA config)."""
    if is_vit(arch):
        from ijepa.vit import create_timm_vit
        return create_timm_vit(arch, drop_path=drop_path, registers=registers, layerscale=layerscale)
    net = getattr(torchvision.models, arch)(weights=None)
    net.num_features = net.fc.in_features
    net.fc = nn.Identity()
    return net


def load_backbone(ckpt, arch="resnet50", key="target_encoder", drop_path=0.0):
    """Return a headless backbone (see build_backbone). `ckpt` may be:
    - '' / 'scratch' / 'random'  -> random init
    - backbone_*.pth             -> plain state dict (torchvision ResNet / timm ViT keys, head excluded)
    - last.pth / ep*.pth         -> full I-JEPA checkpoint; uses ck[key] (target_encoder by default)
    """
    if ckpt in ("", "scratch", "random"):
        return build_backbone(arch, drop_path), "random-init"
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if key in ck and isinstance(ck[key], dict):
        sd = ck[key]
        src = f"{ckpt}[{key}] (epoch {ck.get('epoch')})"
    else:
        sd = ck
        src = ckpt
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v for k, v in sd.items()}
    sd = {(k[len("net."):] if k.startswith("net.") else k): v for k, v in sd.items()}
    # architectural extensions are inferred from the weights, so any variant's checkpoint loads without extra flags
    registers = sd["reg_token"].shape[1] if "reg_token" in sd else 0
    layerscale = 1e-4 if any(k.endswith(("ls1.gamma", "ls2.gamma")) for k in sd) else 0.0
    net = build_backbone(arch, drop_path, registers=registers, layerscale=layerscale)
    if registers or layerscale:
        src += f" [registers={registers} layerscale={'on' if layerscale else 'off'}]"
    sd = {k: v for k, v in sd.items() if not (k.startswith("fc.") or k.startswith("head"))}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not (k.startswith("fc.") or k.startswith("head"))]
    assert not missing and not unexpected, f"state dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
    return net, src


@torch.no_grad()
def extract_features(net, loader, dev):
    """Global-average-pooled backbone features (N, C) and labels (N,), in loader order."""
    net.eval()
    feats, labels = [], []
    for x, y in loader:
        x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = net(x)
        feats.append(f.float().cpu())
        labels.append(y)
    return torch.cat(feats), torch.cat(labels)


def accuracy(logits, target, topk=(1, 5)):
    pred = logits.topk(max(topk), dim=1).indices
    correct = pred.eq(target[:, None])
    return [correct[:, :k].any(1).float().sum().item() for k in topk]


def write_result(path, result):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(result, open(path, "w"), indent=1)
    print("[result]", json.dumps(result), flush=True)
