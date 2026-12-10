"""Data utilities: fast ImageFolder listing with cache, transforms, and I-JEPA multi-block masking."""
import json
import math
import os
import random

import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_EXT = (".jpeg", ".jpg", ".png")


def list_imagefolder(root, cache_dir=None, wnids=None):
    """Return (samples=[(path, label), ...], classes=[wnid, ...]) for an ImageFolder-style root.
    Labels follow sorted class order (torchvision convention). If `wnids` is given, only those
    classes are kept and relabelled 0..len-1 in sorted order. The listing is cached as JSON."""
    root = os.path.abspath(root)
    classes = sorted(d.name for d in os.scandir(root) if d.is_dir())
    if wnids is not None:
        keep = set(wnids)
        classes = [c for c in classes if c in keep]
        assert len(classes) == len(keep), f"missing classes under {root}: {sorted(keep - set(classes))}"
    cache = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cache = os.path.join(cache_dir, root.strip("/").replace("/", "_") + f"_{len(classes)}cls.json")
        if os.path.exists(cache):
            d = json.load(open(cache))
            if d["classes"] == classes:
                return [tuple(s) for s in d["samples"]], classes
    samples = []
    for i, c in enumerate(classes):
        for e in os.scandir(os.path.join(root, c)):
            if e.is_file() and e.name.lower().endswith(IMG_EXT):
                samples.append((e.path, i))
    samples.sort()
    if cache:
        tmp = f"{cache}.tmp{os.getpid()}"
        json.dump({"classes": classes, "samples": samples}, open(tmp, "w"))
        os.replace(tmp, cache)
    return samples, classes


def pil_loader(path, draft_size=None):
    with open(path, "rb") as f:
        img = Image.open(f)
        if draft_size is not None and img.format == "JPEG":
            # DCT-domain downscale for very large JPEGs; keeps size >= draft_size on both axes.
            img.draft("RGB", (draft_size, draft_size))
        return img.convert("RGB")


class ImageListDataset(Dataset):
    def __init__(self, samples, transform, draft_size=None):
        self.samples, self.transform, self.draft_size = samples, transform, draft_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = pil_loader(path, self.draft_size)
        return self.transform(img), label


def pretrain_transform(size=224, scale=(0.3, 1.0)):
    """I-JEPA pretraining augmentation: random resized crop + horizontal flip only (no color aug)."""
    return T.Compose([
        T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(size=224, scale=(0.08, 1.0)):
    return T.Compose([
        T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BILINEAR),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(size=224, resize=256):
    return T.Compose([
        T.Resize(resize, interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class MultiBlockMaskCollator:
    """I-JEPA multi-block masking on a G x G token grid (G = feature-map side of the encoder).

    Per image: `num_targets` target blocks (scale in `target_scale`, aspect in `target_aspect`) and one
    context block (scale in `context_scale`, aspect 1) with the target cells removed. Returns boolean
    masks `ctx` and `tgt` of shape (B, G*G); cells in neither are unseen by both encoder and predictor.
    """

    def __init__(self, grid=7, num_targets=4, target_scale=(0.15, 0.2), target_aspect=(0.75, 1.5),
                 context_scale=(0.85, 1.0), min_context=4, max_tries=20):
        self.g = grid
        self.num_targets = num_targets
        self.target_scale, self.target_aspect = target_scale, target_aspect
        self.context_scale = context_scale
        self.min_context, self.max_tries = min_context, max_tries

    def _block(self, scale, aspect, rng):
        g = self.g
        area = rng.uniform(*scale) * g * g
        ar = rng.uniform(*aspect)
        h = min(g, max(1, int(round(math.sqrt(area * ar)))))
        w = min(g, max(1, int(round(math.sqrt(area / ar)))))
        top, left = rng.randint(0, g - h), rng.randint(0, g - w)
        m = torch.zeros(g, g, dtype=torch.bool)
        m[top:top + h, left:left + w] = True
        return m

    def sample(self, rng):
        for _ in range(self.max_tries):
            tgt = torch.zeros(self.g, self.g, dtype=torch.bool)
            for _ in range(self.num_targets):
                tgt |= self._block(self.target_scale, self.target_aspect, rng)
            ctx = self._block(self.context_scale, (1.0, 1.0), rng) & ~tgt
            if ctx.sum() >= self.min_context:
                return ctx.flatten(), tgt.flatten()
        # fall back: context = everything not targeted (always >= min_context for sane settings)
        ctx = ~tgt
        return ctx.flatten(), tgt.flatten()

    def __call__(self, batch):
        imgs = torch.stack([b[0] for b in batch])
        labels = torch.tensor([b[1] for b in batch])
        rng = random  # seeded per DataLoader worker by torch
        masks = [self.sample(rng) for _ in batch]
        ctx = torch.stack([m[0] for m in masks])
        tgt = torch.stack([m[1] for m in masks])
        return imgs, ctx, tgt, labels


class IndexMaskCollator:
    """I-JEPA masking as token *indices* (ViT): the context encoder processes only the context tokens.

    Same block sampling as MultiBlockMaskCollator on a G x G patch grid (G = 14 for ViT-*/16 at 224). Because the
    number of context/target tokens varies per image, both are truncated to the per-batch minimum (a random subset),
    as in the official implementation. Returns (imgs, ctx_idx (B, Nc), tgt_idx (B, Nt), labels).
    """

    def __init__(self, grid=14, num_targets=4, target_scale=(0.15, 0.2), target_aspect=(0.75, 1.5),
                 context_scale=(0.85, 1.0), min_keep=10, max_tries=20):
        self.sampler = MultiBlockMaskCollator(grid, num_targets, target_scale, target_aspect, context_scale,
                                              min_context=min_keep, max_tries=max_tries)

    def __call__(self, batch):
        imgs = torch.stack([b[0] for b in batch])
        labels = torch.tensor([b[1] for b in batch])
        ctxs, tgts = [], []
        for _ in batch:
            ctx, tgt = self.sampler.sample(random)
            ctxs.append(ctx.nonzero().squeeze(1))
            tgts.append(tgt.nonzero().squeeze(1))
        nc, nt = min(len(c) for c in ctxs), min(len(t) for t in tgts)
        ctx_idx = torch.stack([c[torch.randperm(len(c))[:nc]].sort().values for c in ctxs])
        tgt_idx = torch.stack([t[torch.randperm(len(t))[:nt]].sort().values for t in tgts])
        return imgs, ctx_idx, tgt_idx, labels
