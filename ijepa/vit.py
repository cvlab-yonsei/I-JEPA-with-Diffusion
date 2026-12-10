"""ViT encoder for I-JEPA on top of timm's VisionTransformer.

Matches the official I-JEPA encoder: no class token, fixed 2D sin-cos positional embedding, per-token LayerNorm
output, depth-rescaled init. `forward_tokens(x, idx)` embeds all patches and then keeps only the tokens listed in
`idx` (B, K) before the transformer blocks, so the context encoder never sees the masked patches.

Two optional extensions used by the JEPA variants: register tokens (Darcet et al., extra non-patch tokens that
absorb global information) and LayerScale. `return_layers=K` averages the LayerNormed outputs of the last K blocks
instead of the final one, which is the data2vec-style prediction target.
"""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from ijepa.models import get_2d_sincos_pos_embed


def create_timm_vit(arch, drop_path=0.0, num_classes=0, registers=0, layerscale=0.0):
    """Headless timm ViT in the I-JEPA configuration. `no_embed_class` keeps pos_embed patch-sized (1, N, D) so a
    model with register tokens loads the same positional embedding as one without."""
    return timm.create_model(arch, pretrained=False, num_classes=num_classes, class_token=False, global_pool="avg",
                             fc_norm=False, fix_init=True, drop_path_rate=drop_path, no_embed_class=True,
                             reg_tokens=registers, init_values=(layerscale or None))


class ViTEncoder(nn.Module):
    def __init__(self, arch="vit_base_patch16_224", drop_path=0.0, registers=0, layerscale=0.0):
        super().__init__()
        self.net = create_timm_vit(arch, drop_path, registers=registers, layerscale=layerscale)
        self.embed_dim = self.net.num_features
        self.grid = self.net.patch_embed.grid_size[0]
        self.num_patches = self.net.patch_embed.num_patches
        self.num_registers = registers
        pe = get_2d_sincos_pos_embed(self.embed_dim, self.grid).unsqueeze(0)
        self.net.pos_embed = nn.Parameter(pe, requires_grad=False)  # fixed, as in I-JEPA

    def forward_tokens(self, x, idx=None, return_layers=0, distract=0.0):
        n = self.net
        x = n.patch_embed(x) + n.pos_embed  # (B, N, D)
        if idx is not None:
            g = idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
            own = torch.gather(x, 1, g)  # (B, K, D)
            if distract > 0:
                # n1: replace a fraction of the context tokens by the next image's tokens at the same positions
                foreign = torch.gather(x.roll(1, dims=0), 1, g)
                swap = (torch.rand(own.shape[:2], device=x.device) < distract).unsqueeze(-1)
                own = torch.where(swap, foreign, own)
            x = own
        if self.num_registers:
            x = torch.cat([n.reg_token.expand(x.shape[0], -1, -1).to(x.dtype), x], dim=1)
        x = n.norm_pre(n.patch_drop(x))
        if return_layers <= 0:
            x = n.norm(n.blocks(x))  # per-token LayerNorm
        else:
            outs = []
            first = len(n.blocks) - return_layers
            for i, blk in enumerate(n.blocks):
                x = blk(x)
                if i >= first:
                    outs.append(F.layer_norm(x.float(), (x.shape[-1],)))
            x = torch.stack(outs).mean(0).to(x.dtype)
        return x[:, self.num_registers:] if self.num_registers else x

    def forward(self, x, idx=None, return_layers=0, distract=0.0):
        return self.forward_tokens(x, idx, return_layers, distract)

    def backbone_state_dict(self):
        """State dict loadable into the matching `create_timm_vit(...)` (head excluded)."""
        return {k: v for k, v in self.net.state_dict().items() if not k.startswith("head")}
