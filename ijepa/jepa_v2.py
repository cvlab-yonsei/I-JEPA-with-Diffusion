"""Components for JEPA variants that go beyond the I-JEPA baseline in `train_ijepa_vit.py`.

Two fidelity fixes over the baseline collator/predictor (`mask=perbatch`, `pred=independent`):
  * block *sizes* are drawn once per batch (positions still per image), as in the official implementation, so
    truncating to the per-batch minimum discards far less context;
  * each target block is returned separately and predicted on its own, so target blocks cannot attend to one
    another (in the baseline all four share one predictor sequence, which leaks information between them).

Plus two embedding-distribution regularizers used by later JEPA work:
  * `sigreg` — a moment-matching stand-in for LeJEPA's Sketched Isotropic Gaussian Regularization: project the
    batch of embeddings on random directions and push each projection towards a common-variance Gaussian.
  * `vicreg` — the VICReg variance/covariance terms.
"""
import math
import random

import torch
import torch.nn.functional as F


class BlockMaskCollator:
    """Multi-block masking returning per-block target indices.

    Returns (imgs, ctx_idx (B, Nc), tgt_idx (B, T, Kt), labels). Kt is identical for every block and image because
    the target block size is drawn once per batch; Nc is the per-batch minimum context size (random subset).
    """

    def __init__(self, grid=14, num_targets=4, target_scale=(0.15, 0.2), target_aspect=(0.75, 1.5),
                 context_scale=(0.85, 1.0), min_keep=10, max_tries=20, pad_context=False, fixed_target=None):
        # fixed_target=(h, w): every batch uses this target block size (d10), and items of the form
        # (img, label, blocks (T, 2)) with blocks[0, 0] >= 0 take their target blocks at those (top, left) corners
        self.fixed_target = fixed_target
        self.g = grid
        self.num_targets = num_targets
        self.target_scale, self.target_aspect = target_scale, target_aspect
        self.context_scale = context_scale
        self.min_keep, self.max_tries = min_keep, max_tries
        self.pad_context = pad_context

    def _size(self, scale, aspect, rng):
        g = self.g
        area = rng.uniform(*scale) * g * g
        ar = rng.uniform(*aspect)
        h = min(g, max(1, int(round(math.sqrt(area * ar)))))
        w = min(g, max(1, int(round(math.sqrt(area / ar)))))
        return h, w

    def _place(self, h, w, rng):
        return self._block(rng.randint(0, self.g - h), rng.randint(0, self.g - w), h, w)

    def _block(self, top, left, h, w):
        rows = torch.arange(top, top + h).unsqueeze(1) * self.g
        cols = torch.arange(left, left + w).unsqueeze(0)
        return (rows + cols).flatten()  # cell indices of the block

    def __call__(self, batch):
        rng = random
        g = self.g
        imgs = torch.stack([b[0] for b in batch])
        labels = torch.tensor([b[1] for b in batch])

        th, tw = self.fixed_target or self._size(self.target_scale, self.target_aspect, rng)  # shared by the batch
        ch, cw = self._size(self.context_scale, (1.0, 1.0), rng)
        ch, cw = max(ch, th), max(cw, tw)                                        # context at least one target wide

        tgt_per_img, ctx_per_img = [], []
        for b in batch:
            if self.fixed_target and len(b) > 2 and b[2][0, 0] >= 0:             # d10: the image's planned blocks
                blocks = [self._block(int(t), int(l), th, tw) for t, l in b[2]]
            else:
                blocks = [self._place(th, tw, rng) for _ in range(self.num_targets)]
            covered = torch.zeros(g * g, dtype=torch.bool)
            covered[torch.cat(blocks)] = True
            ctx = None
            for _ in range(self.max_tries):
                cand = self._place(ch, cw, rng)
                cand = cand[~covered[cand]]
                if len(cand) >= self.min_keep:
                    ctx = cand
                    break
            if ctx is None:  # fall back to everything the targets do not cover
                ctx = (~covered).nonzero().squeeze(1)
            tgt_per_img.append(torch.stack(blocks))  # (T, Kt)
            ctx_per_img.append(ctx)

        if self.pad_context:
            # Truncating to the batch minimum throws away most of the context. Instead level every image to the
            # batch *mean*: longer ones are subsampled as before, shorter ones are padded by repeating their own
            # tokens. Keeps ~25% more real context than the minimum at a quarter of the cost of padding to the
            # maximum, where half the sequence would be duplicates.
            nc = max(self.min_keep, int(round(sum(len(c) for c in ctx_per_img) / len(ctx_per_img))))
            ctx_idx = torch.stack([(c[torch.randperm(len(c))[:nc]] if len(c) >= nc
                                    else torch.cat([c, c[torch.randint(len(c), (nc - len(c),))]])).sort().values
                                   for c in ctx_per_img])
        else:
            nc = max(self.min_keep, min(len(c) for c in ctx_per_img))
            ctx_idx = torch.stack([c[torch.randperm(len(c))[:nc]].sort().values for c in ctx_per_img])
        tgt_idx = torch.stack(tgt_per_img)
        return imgs, ctx_idx, tgt_idx, labels


def sigreg_loss(z, n_dirs=256):
    """LeJEPA-style isotropic-Gaussian regularization on (B, D) embeddings.

    Isotropy is measured on the covariance matrix directly: random 1-D projections of a high-dimensional
    anisotropic Gaussian are themselves near-Gaussian with near-equal variance (their variance spread shrinks as
    1/sqrt(D)), so a sketch alone barely sees anisotropy. Gaussianity of the projections is then checked by third
    and fourth moments, which is what the sketch is good for.
    """
    z = z.float()
    z = z - z.mean(0, keepdim=True)
    n, d = z.shape
    cov = (z.T @ z) / max(n - 1, 1)
    cov = cov / cov.diagonal().mean().clamp_min(1e-6)
    # mean (not sum/d) over the d x d residual keeps this in [0, ~1]: a rank-1 embedding scores ~1, an isotropic
    # one scores ~d/n^2 (the Marchenko-Pastur floor). Without it the term starts near d and swamps the JEPA loss.
    iso = (cov - torch.eye(d, device=z.device, dtype=z.dtype)).pow(2).mean()
    w = F.normalize(torch.randn(d, n_dirs, device=z.device, dtype=z.dtype), dim=0)
    ps = z @ w
    ps = ps / ps.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    skew = ps.pow(3).mean(0).pow(2).mean()
    kurt = (ps.pow(4).mean(0) - 3.0).pow(2).mean()
    return iso + skew + kurt


def vicreg_loss(z, gamma=1.0):
    """VICReg variance (hinge) + covariance terms on (B, D) embeddings."""
    z = z.float()
    z = z - z.mean(0, keepdim=True)
    std = torch.sqrt(z.var(0, unbiased=False) + 1e-4)
    var_term = F.relu(gamma - std).mean()
    n, d = z.shape
    cov = (z.T @ z) / max(n - 1, 1)
    cov_term = (cov.pow(2).sum() - cov.pow(2).diagonal().sum()) / d
    return var_term + cov_term


REGULARIZERS = {"none": None, "sigreg": sigreg_loss, "vicreg": vicreg_loss}


# --------------------------------------------------------------------------------------------------------------
# Additional approaches (w-series): change the prediction path or the task, not the representation constraint.
# --------------------------------------------------------------------------------------------------------------
import torch.nn as nn  # noqa: E402
import torchvision.transforms as T  # noqa: E402

from ijepa.data import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from ijepa.models import Block, get_2d_sincos_pos_embed  # noqa: E402


class Projector(nn.Module):
    """Per-token MLP head. The loss is taken in this projected space, so the encoder is not forced to make its own
    representation predictable (the BYOL/SimSiam argument). Downstream still uses the encoder output."""

    def __init__(self, dim, hidden=2048, out=None):
        super().__init__()
        out = out or dim
        self.out_dim = out
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, out))

    def forward(self, x):
        return self.net(x)


class CrossAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, ctx):
        B, N, C = x.shape
        h = self.heads
        q = self.q(x).reshape(B, N, h, C // h).transpose(1, 2)
        kv = self.kv(ctx).reshape(B, ctx.shape[1], 2, h, C // h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, kv[0], kv[1])
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


class CrossPredictor(nn.Module):
    """Predictor where the mask tokens query the context by cross-attention.

    In the baseline predictor the context and the mask tokens share one self-attention sequence, so context tokens
    are rewritten by the mask tokens they attend to. Here the context is read-only: queries are the target-position
    mask tokens, keys/values are the context tokens.
    """

    def __init__(self, enc_dim, dim=384, depth=6, heads=6, grid=14, out_dim=None):
        super().__init__()
        self.dim = dim
        out_dim = out_dim or enc_dim
        self.proj_in = nn.Linear(enc_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos", get_2d_sincos_pos_embed(dim, grid).unsqueeze(0), persistent=False)
        self.self_blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.cross_norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(depth)])
        self.cross = nn.ModuleList([CrossAttention(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, out_dim)
        self.apply(self._init)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for i, blk in enumerate(self.self_blocks):
            blk.attn.proj.weight.data.div_(math.sqrt(2.0 * (i + 1)))
            blk.mlp[2].weight.data.div_(math.sqrt(2.0 * (i + 1)))
            self.cross[i].proj.weight.data.div_(math.sqrt(2.0 * (i + 1)))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, ctx_idx, tgt_idx):
        B = x.shape[0]
        pos = self.pos.expand(B, -1, -1).to(x.dtype)
        c = self.proj_in(x) + torch.gather(pos, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, self.dim))
        q = self.mask_token.to(x.dtype).expand(B, tgt_idx.shape[1], -1) \
            + torch.gather(pos, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.dim))
        for i, blk in enumerate(self.self_blocks):
            q = q + self.cross[i](self.cross_norm[i](q), c)
            q = blk(q, None)
        return self.proj_out(self.norm(q))


class TwoViewTransform:
    """One geometric crop, two appearances: a clean view for the target encoder and a photometrically augmented one
    for the context encoder. I-JEPA uses no colour augmentation at all, so the encoder never has to be invariant to
    appearance; this asks for that invariance while keeping the spatial correspondence the block prediction needs."""

    def __init__(self, size=224, scale=(0.3, 1.0)):
        self.geom = T.Compose([T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BICUBIC),
                               T.RandomHorizontalFlip()])
        self.photo = T.Compose([T.RandomApply([T.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
                                T.RandomGrayscale(p=0.2),
                                T.RandomApply([T.GaussianBlur(9, (0.1, 2.0))], p=0.5)])
        self.norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def __call__(self, img):
        base = self.geom(img)
        return torch.stack([self.norm(base), self.norm(self.photo(base))])  # (2, 3, H, W): clean, augmented


def _gray(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)


def _hue(x, theta):
    """Hue rotation as a rotation of the (I, Q) plane in YIQ space."""
    m1 = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]],
                      device=x.device, dtype=x.dtype)
    m2 = torch.linalg.inv(m1)
    yiq = torch.einsum("ij,bjhw->bihw", m1, x)
    c, s = torch.cos(theta).view(-1, 1, 1), torch.sin(theta).view(-1, 1, 1)
    out = torch.stack([yiq[:, 0], c * yiq[:, 1] - s * yiq[:, 2], s * yiq[:, 1] + c * yiq[:, 2]], dim=1)
    return torch.einsum("ij,bjhw->bihw", m2, out)


def _blur(x, sigma, ksize=9):
    k = torch.arange(ksize, device=x.device, dtype=x.dtype) - ksize // 2
    g = torch.exp(-(k ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    x = F.conv2d(x, g.view(1, 1, 1, -1).expand(3, 1, 1, ksize), padding=(0, ksize // 2), groups=3)
    return F.conv2d(x, g.view(1, 1, -1, 1).expand(3, 1, ksize, 1), padding=(ksize // 2, 0), groups=3)


def photometric_gpu(x):
    """Batched colour jitter (0.4/0.4/0.2/0.1, p=0.8) + grayscale (p=0.2) + blur (p=0.5) on [0,1] GPU tensors.

    Same recipe as the CPU `TwoViewTransform`, moved to the GPU because the CPU version doubled the epoch time.
    One blur sigma is drawn per batch (per-image sigmas would need a per-image kernel); everything else is per image.
    """
    b, dev, dt = x.shape[0], x.device, x.dtype
    jit = (torch.rand(b, device=dev) < 0.8).view(b, 1, 1, 1)
    bri = 1 + (torch.rand(b, 1, 1, 1, device=dev, dtype=dt) * 0.8 - 0.4)
    con = 1 + (torch.rand(b, 1, 1, 1, device=dev, dtype=dt) * 0.8 - 0.4)
    sat = 1 + (torch.rand(b, 1, 1, 1, device=dev, dtype=dt) * 0.4 - 0.2)
    hue = (torch.rand(b, device=dev, dtype=dt) * 0.2 - 0.1) * 2 * math.pi
    y = x * bri
    gy = _gray(y)
    y = (y - gy.mean(dim=(2, 3), keepdim=True)) * con + gy.mean(dim=(2, 3), keepdim=True)
    y = gy + (y - gy) * sat
    y = _hue(y.clamp(0, 1), hue).clamp(0, 1)
    x = torch.where(jit, y, x)
    gs = (torch.rand(b, device=dev) < 0.2).view(b, 1, 1, 1)
    x = torch.where(gs, _gray(x).expand(-1, 3, -1, -1), x)
    bl = (torch.rand(b, device=dev) < 0.5).view(b, 1, 1, 1)
    x = torch.where(bl, _blur(x, float(torch.empty(1).uniform_(0.1, 2.0))), x)
    return x.clamp(0, 1)


def rrc_flip_gpu(x, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3)):
    """Batched RandomResizedCrop + horizontal flip on GPU tensors (N, C, H, W), back to the input size (bilinear).
    Area fraction and log aspect ratio are drawn per image as in torchvision; a box wider or taller than the image is
    clamped to it instead of redrawn."""
    n, dev = x.shape[0], x.device
    area = torch.empty(n, device=dev).uniform_(*scale)
    r = torch.empty(n, device=dev).uniform_(math.log(ratio[0]), math.log(ratio[1])).exp()
    w, h = (area * r).sqrt().clamp(max=1.0), (area / r).sqrt().clamp(max=1.0)   # box side / image side
    cx, cy = (torch.rand(n, device=dev) * 2 - 1) * (1 - w), (torch.rand(n, device=dev) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = w * flip, cx, h, cy
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid.to(x.dtype), mode="bilinear", padding_mode="reflection", align_corners=False)


def raw_transform(size=224, scale=(0.3, 1.0)):
    """Geometric augmentation only, left in [0,1]: the photometric part and the normalization happen on the GPU."""
    return T.Compose([T.RandomResizedCrop(size, scale=scale, interpolation=T.InterpolationMode.BICUBIC),
                      T.RandomHorizontalFlip(), T.ToTensor()])
