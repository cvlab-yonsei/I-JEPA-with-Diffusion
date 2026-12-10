"""I-JEPA with a ResNet context/target encoder and a small transformer predictor.

Adaptation of I-JEPA (Assran et al., 2023) to a CNN: the encoder maps a 224x224 image to a 7x7 feature map
(ResNet-50: stride 32, 2048 channels), whose cells play the role of ViT patch tokens. The context encoder
sees the image with non-context cells zeroed out (32x32 px each); the EMA target encoder sees the full image.
The predictor takes context tokens + learnable mask tokens (with 2D sin-cos positions) and regresses the
layer-normalised target-encoder features at the target cells (smooth-L1 loss, as in the official code).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def get_2d_sincos_pos_embed(dim, grid):
    """(grid*grid, dim) fixed 2D sin-cos positional embedding (as in MAE / I-JEPA)."""
    assert dim % 4 == 0
    gh = torch.arange(grid, dtype=torch.float32)
    gw = torch.arange(grid, dtype=torch.float32)
    gy, gx = torch.meshgrid(gh, gw, indexing="ij")

    def emb_1d(pos, d):
        omega = torch.arange(d // 2, dtype=torch.float32) / (d / 2.0)
        omega = 1.0 / (10000 ** omega)
        out = pos.flatten()[:, None] * omega[None, :]
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    return torch.cat([emb_1d(gy, dim // 2), emb_1d(gx, dim // 2)], dim=1)


class ResNetEncoder(nn.Module):
    """torchvision ResNet without the classifier; forward returns tokens (B, H*W, C) from the last stage."""

    def __init__(self, arch="resnet50"):
        super().__init__()
        self.net = getattr(torchvision.models, arch)(weights=None)
        self.embed_dim = self.net.fc.in_features
        self.net.fc = nn.Identity()

    def feature_map(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        return x  # (B, C, H, W)

    def forward(self, x):
        return self.feature_map(x).flatten(2).transpose(1, 2)  # (B, N, C)

    def backbone_state_dict(self):
        """State dict loadable into a plain torchvision ResNet (fc excluded)."""
        return {k: v for k, v in self.net.state_dict().items() if not k.startswith("fc.")}


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, attn_mask):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)  # mask: (B,1,1,N) bool, True=attend
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x, attn_mask):
        x = x + self.attn(self.norm1(x), attn_mask)
        return x + self.mlp(self.norm2(x))


class Predictor(nn.Module):
    """Narrow transformer: context tokens (projected) + mask tokens at target cells -> target-feature predictions."""

    def __init__(self, enc_dim, dim=384, depth=6, heads=6, grid=7):
        super().__init__()
        self.grid = grid
        self.proj_in = nn.Linear(enc_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos", get_2d_sincos_pos_embed(dim, grid).unsqueeze(0), persistent=False)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, enc_dim)
        self.apply(self._init)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for i, blk in enumerate(self.blocks):  # rescale residual branches by depth (I-JEPA / BEiT style)
            blk.attn.proj.weight.data.div_(math.sqrt(2.0 * (i + 1)))
            blk.mlp[2].weight.data.div_(math.sqrt(2.0 * (i + 1)))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, ctx, tgt):
        """x: (B,N,enc_dim) context-encoder tokens; ctx, tgt: (B,N) bool. Returns (B,N,enc_dim)."""
        h = self.proj_in(x)
        h = torch.where(ctx.unsqueeze(-1), h, self.mask_token.to(h.dtype).expand_as(h))
        h = h + self.pos.to(h.dtype)
        attn_mask = (ctx | tgt)[:, None, None, :]  # cells outside context and targets are dropped from attention
        for blk in self.blocks:
            h = blk(h, attn_mask)
        return self.proj_out(self.norm(h))


class IndexPredictor(nn.Module):
    """I-JEPA predictor for token-index masks (ViT path).

    Input: context tokens (B, Nc, enc_dim) with their patch indices, and the target patch indices. The sequence
    [proj(context) + pos(ctx_idx) ; mask_token + pos(tgt_idx)] goes through a narrow transformer; the outputs at the
    target slots are normalised and projected back to enc_dim. All target blocks are predicted in one pass.
    """

    def __init__(self, enc_dim, dim=384, depth=12, heads=12, grid=14, out_dim=None):
        super().__init__()
        self.dim = dim
        self.proj_in = nn.Linear(enc_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos", get_2d_sincos_pos_embed(dim, grid).unsqueeze(0), persistent=False)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, out_dim or enc_dim)
        self.apply(Predictor._init)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        for i, blk in enumerate(self.blocks):
            blk.attn.proj.weight.data.div_(math.sqrt(2.0 * (i + 1)))
            blk.mlp[2].weight.data.div_(math.sqrt(2.0 * (i + 1)))

    def forward(self, x, ctx_idx, tgt_idx):
        B, Nc, _ = x.shape
        Nt = tgt_idx.shape[1]
        pos = self.pos.expand(B, -1, -1)
        h = self.proj_in(x) + torch.gather(pos, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, self.dim)).to(x.dtype)
        m = self.mask_token.to(x.dtype).expand(B, Nt, -1) + torch.gather(pos, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.dim)).to(x.dtype)
        h = torch.cat([h, m], dim=1)
        for blk in self.blocks:
            h = blk(h, None)
        return self.proj_out(self.norm(h[:, Nc:]))  # (B, Nt, enc_dim)


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, m: float):
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(m).add_(po.detach(), alpha=1.0 - m)


def cells_to_pixel_mask(mask, grid, size):
    """(B, grid*grid) bool -> (B,1,size,size) float pixel mask (1 = visible)."""
    B = mask.shape[0]
    m = mask.view(B, 1, grid, grid).float()
    return F.interpolate(m, size=(size, size), mode="nearest")
