"""Real ImageNet + LightningDiT synthetic pool for JEPA pretraining ("d-series").

Pool layout (written by synth/generate.py): <root>/img/<idx // 10000:03d>/<idx:07d>_{a,b}.jpg, 256x256, where
`a` is a class-conditional sample and `b` its sibling (a re-noised to t* and integrated back with fresh noise: same
layout and object, resampled detail). Finished chunks are listed in <root>/manifest/*.json as [[idx, class], ...].

MixedDataset indexes real images as 0..n_real-1 and pool items as n_real..n_real+n_synth-1. MixSampler keeps the
epoch length of the real-only run (same number of optimizer steps as every other variant) and fills a fraction
`ratio` of each epoch with pool items, cycling through the pool in a fixed random order so every synthetic image is
used equally often. The label slot carries 1 for synthetic and 0 for real samples (training never uses labels).

Pair mode returns (2, 3, H, W) = [target view, context view], the layout the two-view path of the trainer already
consumes. For a synthetic item the two views are the two siblings, in random order, under one shared crop and flip,
so token positions correspond; for a real image both views are the same image.

d4 (SDEditPairDataset) uses no extra images: synth/sdedit_real.py writes one regenerated copy of every real training
image (ADM center crop to 256 -> VA-VAE -> re-noised to t* -> integrated back unconditionally -> decoded) to
<root>/img/<idx // 10000:03d>/<idx:07d>.jpg, idx = position in the sorted training list, listed in
<root>/manifest/*.json as [[idx, path relative to the training root], ...]. A fraction `prob` of the samples is served
as the pair (center-cropped real image, its regeneration), both on the same 256 x 256 grid under one crop and flip.

d5-d7 use regenerations at several perturbation strengths t* (one pool per level). With L levels the dataset indexes
level l of image k as l * n + k; CurriculumSampler picks the level of every sample from a schedule over epochs that
moves from the first (weakest) to the last (strongest) level, so a curriculum needs no state in the loader workers.
"""
import glob
import json
import os
import random

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset, Sampler

from ijepa.data import IMAGENET_MEAN, IMAGENET_STD, pil_loader


def adm_center_crop(img, size=256):
    """ADM / LightningDiT center crop (tokenizer/vavae.py: center_crop_arr): BOX-halve while >= 2*size, bicubic resize of
    the short side to `size`, center crop. Must match synth/sdedit_real.py pixel for pixel."""
    while min(*img.size) >= 2 * size:
        img = img.resize(tuple(x // 2 for x in img.size), resample=Image.BOX)
    scale = size / min(*img.size)
    img = img.resize(tuple(round(x * scale) for x in img.size), resample=Image.BICUBIC)
    left, top = (img.size[0] - size) // 2, (img.size[1] - size) // 2
    return img.crop((left, top, left + size, top + size))


def shared_views(imgs, size, scale, norm):
    """One random resized crop + flip applied identically to every image in `imgs` (all of the same size)."""
    i, j, h, w = T.RandomResizedCrop.get_params(imgs[0], scale, (3 / 4, 4 / 3))
    flip = random.random() < 0.5
    out = []
    for im in imgs:
        v = TF.resized_crop(im, i, j, h, w, [size, size], interpolation=T.InterpolationMode.BICUBIC)
        out.append(norm(TF.hflip(v) if flip else v))
    return out


def list_synth(root):
    """[(path_a, path_b, class), ...] for every finished chunk, sorted by index."""
    items = []
    for man in sorted(glob.glob(os.path.join(root, "manifest", "*.json"))):
        for idx, cls in json.load(open(man)):
            d = os.path.join(root, "img", f"{idx // 10000:03d}")
            items.append((idx, os.path.join(d, f"{idx:07d}_a.jpg"), os.path.join(d, f"{idx:07d}_b.jpg"), cls))
    items.sort()
    return [it[1:] for it in items]


class MixedDataset(Dataset):
    def __init__(self, real, synth, size=224, scale=(0.3, 1.0), pairs=False):
        self.real, self.synth, self.pairs = real, synth, pairs
        self.size, self.scale = size, scale
        self.norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.real) + len(self.synth)

    def _views(self, imgs):
        return shared_views(imgs, self.size, self.scale, self.norm)

    def __getitem__(self, k):
        if k < len(self.real):
            (x,) = self._views([pil_loader(self.real[k][0])])
            return (torch.stack([x, x]) if self.pairs else x), 0
        a, b, _ = self.synth[k - len(self.real)]
        if not self.pairs:
            (x,) = self._views([pil_loader(a)])
            return x, 1
        ims = [pil_loader(a), pil_loader(b)]
        if random.random() < 0.5:
            ims.reverse()
        return torch.stack(self._views(ims)), 1


class MixSampler(Sampler):
    """Distributed sampler: per epoch, n_real // world * world indices, a fraction `ratio` of them from the pool."""

    def __init__(self, n_real, n_synth, ratio, num_replicas, rank, seed=0):
        assert 0.0 <= ratio <= 1.0 and (n_synth > 0 or ratio == 0.0)
        self.n_real, self.n_synth, self.world, self.rank, self.seed = n_real, n_synth, num_replicas, rank, seed
        self.total = n_real // num_replicas * num_replicas
        self.n_syn = int(round(ratio * self.total))
        self.epoch = 0
        g = torch.Generator().manual_seed(seed + 7919)
        self.pool_order = torch.randperm(n_synth, generator=g) if n_synth else torch.zeros(0, dtype=torch.long)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.total // self.world

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        real = torch.randperm(self.n_real, generator=g)[: self.total - self.n_syn]
        pos = (self.epoch * self.n_syn + torch.arange(self.n_syn)) % max(self.n_synth, 1)
        syn = self.pool_order[pos] + self.n_real
        idx = torch.cat([real, syn])[torch.randperm(self.total, generator=g)]
        return iter(idx[self.rank::self.world].tolist())


def list_sdedit(root, samples, data_root):
    """Regenerated path for every training sample (None where the chunk is not finished), aligned with `samples`."""
    out = [None] * len(samples)
    data_root = os.path.abspath(data_root)
    for man in sorted(glob.glob(os.path.join(root, "manifest", "*.json"))):
        for idx, rel in json.load(open(man)):
            assert idx < len(samples) and os.path.relpath(samples[idx][0], data_root) == rel, \
                f"{man}: index {idx} is {rel} in the pool but {samples[idx][0] if idx < len(samples) else '-'} here"
            out[idx] = os.path.join(root, "img", f"{idx // 10000:03d}", f"{idx:07d}.jpg")
    return out


class SDEditPairDataset(Dataset):
    """d4-d7: every item is a real training image. With probability `prob` (and a regeneration available) it is returned
    as the pair [target view, context view] = (ADM-center-cropped real image, its regeneration) in random order, under
    one crop and flip on the shared 256 x 256 grid (token positions correspond); otherwise as the usual random resized
    crop of the full image, duplicated. The label slot is 1 for pairs, 0 otherwise.
    `regen` is one list aligned with `real` (a single level) or a list of such lists (levels; index l * n + k).
    copies=True (d16): the lists are K regenerations of one level with different noise seeds instead; the dataset has
    one item per real image and every pair uses one of its K regenerations, drawn uniformly at random."""

    def __init__(self, real, regen, size=224, scale=(0.3, 1.0), prob=0.5, copies=False):
        levels = regen if regen and isinstance(regen[0], list) else [regen]
        assert all(len(r) == len(real) for r in levels) and 0.0 < prob <= 1.0
        self.real, self.levels, self.prob, self.size, self.scale = real, levels, prob, size, scale
        self.copies = copies
        self.norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __len__(self):
        return len(self.real) * (1 if self.copies else len(self.levels))

    def __getitem__(self, k):
        if self.copies:
            have = [c[k] for c in self.levels if c[k] is not None]
            regen = random.choice(have) if have else None
        else:
            level, k = divmod(k, len(self.real))
            regen = self.levels[level][k]
        img = pil_loader(self.real[k][0])
        if regen is not None and random.random() < self.prob:
            ims = [adm_center_crop(img, 256), pil_loader(regen)]
            if random.random() < 0.5:
                ims.reverse()
            return torch.stack(shared_views(ims, self.size, self.scale, self.norm)), 1
        (x,) = shared_views([img], self.size, self.scale, self.norm)
        return torch.stack([x, x]), 0


REGION_GRID, REGION_CROP, REGION_BLOCK, REGION_BLOCKS = 16, 14, 6, 4   # latent side, ViT-patch side of the crop,
                                                                       # target block side, target blocks per image


def region_plan(idx, seed=0, crop=REGION_CROP, block=REGION_BLOCK, n=REGION_BLOCKS, grid=REGION_GRID):
    """d10: fixed per-image plan shared by synth/sdedit_region.py (which regenerates only the target blocks) and
    SDEditRegionPairDataset (which uses the same blocks as JEPA targets). A 224 crop of the 256 ADM crop taken at a
    16-pixel-aligned offset puts the 14 x 14 ViT patches exactly on 14 x 14 of the 16 x 16 VA-VAE latent tokens.
    Returns (ox, oy) = crop offset in tokens and [(top, left), ...] block corners in the crop's 14 x 14 grid."""
    r = random.Random(seed * 1_000_003 + idx)
    ox, oy = r.randint(0, grid - crop), r.randint(0, grid - crop)
    return ox, oy, [(r.randint(0, crop - block), r.randint(0, crop - block)) for _ in range(n)]


def region_latent_mask(plan, block=REGION_BLOCK, grid=REGION_GRID):
    """(grid, grid) bool mask of the latent tokens covered by the plan's target blocks."""
    ox, oy, blocks = plan
    m = torch.zeros(grid, grid, dtype=torch.bool)
    for top, left in blocks:
        m[oy + top: oy + top + block, ox + left: ox + left + block] = True
    return m


class SDEditRegionPairDataset(Dataset):
    """d10 / d10c: like SDEditPairDataset, but a pair uses the image's fixed region_plan: the token-aligned 224 crop
    (plus a random flip shared by both images) and the plan's blocks as the JEPA targets, which the collator takes
    instead of sampling. The direction is fixed: [target view, context view] = (regeneration, real image), i.e. the
    target encoder sees the regenerated image and the context encoder the real one.
    d10 passes regenerations in which only the target blocks were re-noised (synth/sdedit_region.py), so context
    pixels are the real image's; d10c passes the whole-image regenerations of d4 with the same plans (control).
    Items are (views (2, 3, 224, 224), is_pair, blocks (n, 2) long; -1 for plain samples)."""

    def __init__(self, real, regen, size=224, scale=(0.3, 1.0), prob=0.5, seed=0, context_regen=False, random_dir=False):
        # context_regen (d11): [target view, context view] = (real image, regeneration) instead
        # random_dir (d12): either direction with probability 1/2 per pair, as in d4's SDEditPairDataset
        assert len(regen) == len(real) and 0.0 < prob <= 1.0 and size == REGION_CROP * 16
        assert not (context_regen and random_dir)
        self.context_regen, self.random_dir = context_regen, random_dir
        self.real, self.regen, self.prob, self.size, self.scale, self.seed = real, regen, prob, size, scale, seed
        self.norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.none = torch.full((REGION_BLOCKS, 2), -1, dtype=torch.long)

    def __len__(self):
        return len(self.real)

    def __getitem__(self, k):
        img = pil_loader(self.real[k][0])
        if self.regen[k] is not None and random.random() < self.prob:
            ox, oy, blocks = region_plan(k, self.seed)
            box = (ox * 16, oy * 16, ox * 16 + self.size, oy * 16 + self.size)
            ims = [pil_loader(self.regen[k]).crop(box), adm_center_crop(img, 256).crop(box)]
            if self.context_regen or (self.random_dir and random.random() < 0.5):
                ims.reverse()
            blocks = torch.tensor(blocks, dtype=torch.long)
            if random.random() < 0.5:
                ims = [TF.hflip(im) for im in ims]
                blocks[:, 1] = REGION_CROP - REGION_BLOCK - blocks[:, 1]
            return torch.stack([self.norm(im) for im in ims]), 1, blocks
        (x,) = shared_views([img], self.size, self.scale, self.norm)
        return torch.stack([x, x]), 0, self.none


class SDEditMultiDataset(Dataset):
    """d8: every item is a real training image together with all of its regenerations, [real, level 0, level 1, ...]
    (the real image ADM-center-cropped), under one crop and flip on the shared 256 x 256 grid. Returned as uint8
    (K, 3, H, W) and normalised on the GPU: K float32 views per sample would overflow the loader's shared memory.
    An image without a regeneration at some level repeats the real view in that slot."""

    def __init__(self, real, levels, size=224, scale=(0.3, 1.0)):
        assert levels and all(len(r) == len(real) for r in levels)
        self.real, self.levels, self.size, self.scale = real, levels, size, scale

    def __len__(self):
        return len(self.real)

    def __getitem__(self, k):
        img = adm_center_crop(pil_loader(self.real[k][0]), 256)
        ims = [img] + [pil_loader(lv[k]) if lv[k] is not None else img for lv in self.levels]
        return torch.stack(shared_views(ims, self.size, self.scale, TF.pil_to_tensor)), 1


def level_probs(epoch, epochs, n_levels):
    """Curriculum over levels ordered weak -> strong: the position (L-1) * epoch / (epochs-1) moves linearly from the
    first to the last level; between two levels the samples are split by the fractional part."""
    pos = (n_levels - 1) * epoch / max(epochs - 1, 1)
    lo = min(int(pos), n_levels - 1)
    p = torch.zeros(n_levels)
    p[lo] = 1.0 - (pos - lo)
    if lo + 1 < n_levels:
        p[lo + 1] = pos - lo
    return p


class CurriculumSampler(Sampler):
    """Distributed sampler over n images (n // world * world per epoch, like DistributedSampler with drop_last) that
    tags every sample with a level drawn from level_probs(epoch): yields level * n + k."""

    def __init__(self, n, n_levels, epochs, num_replicas, rank, seed=0):
        self.n, self.n_levels, self.epochs, self.world, self.rank, self.seed = n, n_levels, epochs, num_replicas, rank, seed
        self.total = n // num_replicas * num_replicas
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def probs(self):
        return level_probs(self.epoch, self.epochs, self.n_levels)

    def __len__(self):
        return self.total // self.world

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        k = torch.randperm(self.n, generator=g)[: self.total]
        level = torch.multinomial(self.probs(), self.total, replacement=True, generator=g)
        return iter((level * self.n + k)[self.rank::self.world].tolist())
