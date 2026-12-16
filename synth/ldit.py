"""LightningDiT-XL/1 (800 ep) + VA-VAE f16d32 sampler for synthetic ImageNet-256 images.

Wraps the official code (hustvl/LightningDiT, MIT; checkout at $LDIT_ROOT) and reproduces its sampling setup
(configs/reproductions/lightningdit_xl_vavae_f16d32_800ep_cfg.yaml): linear flow path x_t = t*x_data + (1-t)*noise,
velocity prediction, Euler ODE on the shifted grid t' = s*t / (1 + (s-1)*t) with s = 0.3, CFG scale 6.7 applied only
for t >= 0.125 (CFG interval) and only to the first 3 latent channels (as in the official forward_with_cfg).
Differences: a configurable number of steps (the official FID run uses 250), the unconditional pass is skipped where
CFG is off (same result, less compute), bf16 autocast.

`branch` re-noises a finished latent to time t* and integrates t* -> 1 again with fresh noise: an SDEdit-style
sibling that shares everything the sampler has fixed above noise level t* (layout, object, pose) and resamples the
rest (texture, fine detail).
"""
import os
import sys

import torch

# official code checkout and the directory holding lightningdit-xl-imagenet256-800ep.pt,
# vavae-imagenet256-f16d32-dinov2.pt and latents_stats.pt
LDIT_ROOT = os.environ.get("LDIT_ROOT", "/home/data_sb/third_party/LightningDiT")
WEIGHTS = os.environ.get("LDIT_WEIGHTS", "/dataset/pretrained_weight/LightningDiT")
sys.path.insert(0, LDIT_ROOT)
from models.lightningdit import LightningDiT_models  # noqa: E402
from tokenizer.autoencoder import AutoencoderKL  # noqa: E402

NULL_CLASS = 1000


def shifted_grid(steps, shift=0.3):
    t = torch.linspace(0, 1, steps)
    return shift * t / (1 + (shift - 1) * t) if shift > 0 else t


class LDiTSampler:
    def __init__(self, device="cuda", ckpt="lightningdit-xl-imagenet256-800ep.pt", cfg=6.7, cfg_start=0.125,
                 cfg_channels=3, shift=0.3, steps=250):
        self.dev = torch.device(device)
        self.cfg, self.cfg_start, self.cfg_channels, self.shift, self.steps = cfg, cfg_start, cfg_channels, shift, steps
        m = LightningDiT_models["LightningDiT-XL/1"](input_size=16, num_classes=1000, use_qknorm=False, use_swiglu=True,
                                                      use_rope=True, use_rmsnorm=True, wo_shift=False, in_channels=32)
        sd = torch.load(os.path.join(WEIGHTS, ckpt), map_location="cpu", weights_only=False)
        sd = sd.get("ema", sd)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        assert not unexpected and all("pos_embed" in k for k in missing), (missing, unexpected)
        self.model = m.to(self.dev).eval()
        vae = AutoencoderKL(embed_dim=32, ch_mult=(1, 1, 2, 2, 4), ckpt_path=os.path.join(WEIGHTS, "vavae-imagenet256-f16d32-dinov2.pt"))
        self.vae = vae.to(self.dev).eval()
        st = torch.load(os.path.join(WEIGHTS, "latents_stats.pt"), map_location="cpu", weights_only=False)
        self.lat_mean, self.lat_std = st["mean"].to(self.dev), st["std"].to(self.dev)

    @torch.no_grad()
    def velocity(self, x, t, y):
        tt = torch.full((x.shape[0],), float(t), device=self.dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.cfg > 1.0 and t >= self.cfg_start:
                out = self.model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, torch.full_like(y, NULL_CLASS)])).float()
                c, u = out.chunk(2)
                k = self.cfg_channels
                return torch.cat([u[:, :k] + self.cfg * (c[:, :k] - u[:, :k]), c[:, k:]], 1)
            return self.model(x, tt, y).float()

    @torch.no_grad()
    def integrate(self, x, y, t_from=0.0):
        grid = shifted_grid(self.steps, self.shift).tolist()
        if t_from > 0:
            grid = [t_from] + [t for t in grid if t > t_from]
        for t0, t1 in zip(grid[:-1], grid[1:]):
            x = x + (t1 - t0) * self.velocity(x, t0, y)
        return x

    @torch.no_grad()
    def sample(self, y, gen=None):
        """y (B,) class ids -> latent (B, 32, 16, 16) in the normalised space."""
        z = torch.randn(y.shape[0], 32, 16, 16, device=self.dev, generator=gen)
        return self.integrate(z, y)

    @torch.no_grad()
    def branch(self, x1, y, t_star, gen=None):
        """Sibling of x1: re-noise to t_star (x = t*x1 + (1-t)*eps) and integrate back to t = 1."""
        eps = torch.randn(x1.shape, device=self.dev, generator=gen)
        return self.integrate(t_star * x1 + (1 - t_star) * eps, y, t_from=t_star)

    @torch.no_grad()
    def branch_region(self, x1, mask, y, t_star, gen=None):
        """branch() restricted to `mask` (B, 1, 16, 16) bool: only masked tokens are re-noised and resampled. After
        every Euler step the unmasked tokens are reset to their point on x1's own flow path, t x1 + (1-t) eps, with
        the same eps (replacement-style inpainting), so the model always sees one noise level and they end at x1."""
        eps = torch.randn(x1.shape, device=self.dev, generator=gen)
        grid = shifted_grid(self.steps, self.shift).tolist()
        grid = [t_star] + [t for t in grid if t > t_star]
        grid[-1] = 1.0
        x = t_star * x1 + (1 - t_star) * eps
        for t0, t1 in zip(grid[:-1], grid[1:]):
            x = x + (t1 - t0) * self.velocity(x, t0, y)
            x = torch.where(mask, x, t1 * x1 + (1 - t1) * eps)
        return x

    @torch.no_grad()
    def decode(self, x):
        """normalised latent -> uint8 images (B, 256, 256, 3) on CPU."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            img = self.vae.decode(x * self.lat_std + self.lat_mean).float()
        return torch.clamp(127.5 * img + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8)
