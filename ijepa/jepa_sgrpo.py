"""Stochastic multi-hypothesis predictor trained with GRPO ("s-series").

Idea: for one condition c = (visible context, positions of one target block) the predictor draws G hypotheses for the
block's target features instead of one. The hypotheses compete, and a sampler learns to draw the good ones.

Why the obvious construction does nothing
-----------------------------------------
Make the predictor a Gaussian policy over output features, p ~ N(mu(c), sigma(c)^2), reward r = -error(p, target), and
run GRPO on it. With this reward the score-function gradient has the same expectation as the regression gradient
(E[r * grad log pi] = grad E[r] = -grad E||mu + sigma*xi - h||^2), so mu goes to the conditional mean exactly as in
I-JEPA and sigma goes to 0: plain regression with extra variance. Two things have to change for "sample the good ones"
to mean something:
  1. the objective must reward the best of the group, not the average (best-of-G, the pass@k analogue of GRPO's pass@1),
     otherwise every hypothesis is pulled to the same conditional mean;
  2. the hypotheses must be able to differ in a structured way (a multimodal predictor), otherwise there is nothing to
     select between.

Construction
------------
    trunk     shared predictor layers, run once per condition
    sampler   pi_phi(eps | c) = N(mu_phi(c), diag sigma_phi(c)^2) over a small latent code eps in R^d (the "policy";
              its action is a code, not the features). Zero-initialised, so it starts at the reference N(0, I).
    generator the last H predictor layers, run once per sampled code: eps_i is projected and added to the target
              slots, giving hypothesis p_i = g(c, eps_i). Deterministic given eps_i.

Three gradient paths (eps_i is sampled and detached, so they do not mix):
    generator, trunk, context encoder   pathwise, relaxed winner-takes-all on the G hypotheses:
                                        L_gen = sum_i w_i err_i,  w = (1 - eta) * onehot(argmin err) + eta / G
                                        The winner is pulled to the target, the others are left free to cover other
                                        plausible completions; eta keeps losers from dying. G = 1 is plain I-JEPA.
    sampler (and through it the trunk   score function, GRPO: r_i = -err_i,
    and context encoder)                A_i = (r_i - mean_group r) / std, clipped, L_pg = -mean A_i log pi(eps_i | c).
                                        Raises the probability of codes whose hypothesis won. For the context encoder
                                        this is a new signal: the context must say *which* completion is right.
    sampler                             KL(pi_phi(.|c) || N(0, I)), GRPO's KL to the reference policy. Keeps the
                                        sampler from collapsing to a point (all hypotheses identical, advantages 0).

Advantages are not divided by a std (Dr. GRPO). Rewards are expressed in units of the batch-mean error, so A_i is the
relative error advantage of hypothesis i over its group. Dividing by a per-group, or even a batch-level, std blows
tiny differences up to unit advantages when the hypotheses barely differ: in a toy where the context fixes the answer
the sampler then chased noise and drifted to KL ~ 6-14 nats from the reference. With relative advantages it does not.
Updates are on-policy, one step per sample, so the PPO ratio is 1 at the update and its clip never binds; the
advantage clip plays that role.

Known risks: (a) the generator ignores eps -> all hypotheses equal -> reduces to I-JEPA (safe failure; watch `div`);
(b) with large G the best of G can match the target by enumeration even from an uninformative context, which would
weaken the encoder's signal (keep G small; watch `gap`).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ijepa.models import IndexPredictor, Predictor


class StochasticIndexPredictor(IndexPredictor):
    """IndexPredictor whose last `hyp_depth` blocks run once per sampled latent code."""

    def __init__(self, enc_dim, dim=384, depth=6, heads=6, grid=14, out_dim=None, hyp_depth=2, code_dim=32):
        super().__init__(enc_dim, dim, depth, heads, grid, out_dim)
        assert 0 < hyp_depth <= depth
        self.hyp_depth, self.code_dim = hyp_depth, code_dim
        self.prior_norm = nn.LayerNorm(dim)
        self.prior_head = nn.Linear(dim, 2 * code_dim)
        self.code_proj = nn.Linear(code_dim, dim)
        for m in (self.prior_norm, self.prior_head, self.code_proj):
            m.apply(Predictor._init)
        nn.init.zeros_(self.prior_head.weight); nn.init.zeros_(self.prior_head.bias)   # start at N(0, I)

    def forward(self, x, ctx_idx, tgt_idx, n_hyp=0):
        """n_hyp = 0: deterministic path (code 0). n_hyp = G > 0: returns
        pred (M, G, Nt, out), logp (M, G) of the detached codes under the sampler, kl (M,) to N(0, I), codes (M, G, d)."""
        M, Nc, _ = x.shape
        Nt = tgt_idx.shape[1]
        pos = self.pos.expand(M, -1, -1)
        h = self.proj_in(x) + torch.gather(pos, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, self.dim)).to(x.dtype)
        m = self.mask_token.to(x.dtype).expand(M, Nt, -1) + torch.gather(pos, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, self.dim)).to(x.dtype)
        h = torch.cat([h, m], dim=1)
        split = len(self.blocks) - self.hyp_depth
        for blk in self.blocks[:split]:
            h = blk(h, None)
        stats = self.prior_head(self.prior_norm(h[:, Nc:].mean(1))).float()          # (M, 2d)
        mu, logstd = stats[:, :self.code_dim], stats[:, self.code_dim:].clamp(-5.0, 2.0)
        if n_hyp == 0:
            codes = torch.zeros(M, 1, self.code_dim, device=x.device)
        else:
            codes = (mu.unsqueeze(1) + logstd.exp().unsqueeze(1) * torch.randn(M, n_hyp, self.code_dim, device=x.device)).detach()
        G = codes.shape[1]
        hg = h.repeat_interleave(G, dim=0)                                             # (M*G, Nc+Nt, dim)
        add = self.code_proj(codes.reshape(M * G, self.code_dim).to(hg.dtype))
        hg = torch.cat([hg[:, :Nc], hg[:, Nc:] + add.unsqueeze(1)], dim=1)
        for blk in self.blocks[split:]:
            hg = blk(hg, None)
        pred = self.proj_out(self.norm(hg[:, Nc:])).reshape(M, G, Nt, -1)
        if n_hyp == 0:
            return pred[:, 0]
        z = (codes - mu.unsqueeze(1)) / logstd.exp().unsqueeze(1)
        logp = (-0.5 * z.pow(2) - logstd.unsqueeze(1) - 0.5 * math.log(2 * math.pi)).sum(-1)       # (M, G)
        kl = 0.5 * ((2 * logstd).exp() + mu.pow(2) - 1.0 - 2 * logstd).sum(-1)                       # (M,)
        return pred, logp, kl, codes


def sgrpo_loss(pred, logp, kl, target, eta=0.05, pg=1.0, kl_coef=0.05, clip=3.0):
    """pred (M, G, K, D), logp (M, G), kl (M,), target (M, K, D) -> (loss, stats).

    loss = L_gen + pg * (L_pg + kl_coef * L_kl); pg = 0 trains only the multi-hypothesis generator (sampler stays at
    N(0, I)), and with G = 1 L_gen is the plain JEPA loss.
    """
    M, G = pred.shape[:2]
    err = F.smooth_l1_loss(pred, target.unsqueeze(1).expand_as(pred), reduction="none").mean((-1, -2))   # (M, G)
    with torch.no_grad():
        e = err.detach()
        best = e.argmin(1)
        w = torch.full_like(e, eta / G)
        w.scatter_add_(1, best.unsqueeze(1), torch.full((M, 1), 1.0 - eta, device=e.device, dtype=e.dtype))
        mean_err = e.mean(1)
        r = -e / mean_err.mean().clamp_min(1e-8)                          # reward in units of the batch-mean error
        adv = (r - r.mean(1, keepdim=True)).clamp(-clip, clip)            # group-relative, no std division (Dr. GRPO)
        p_ = pred.detach().float().flatten(2)
        div = (torch.cdist(p_, p_).sum((1, 2)) / max(G * (G - 1), 1)).mean() / math.sqrt(p_.shape[-1])
        e_best = e.min(1).values
        vals = torch.stack([mean_err.mean(), e_best.mean(), ((mean_err - e_best) / mean_err.clamp_min(1e-8)).mean(),
                            div, kl.detach().float().mean(), adv.abs().mean()]).tolist()   # one host sync
        stats = dict(zip(("err_mean", "err_best", "gap", "div", "kl", "adv_abs"), vals))
    loss_gen = (w * err).sum(1).mean()
    loss_pg = -(adv * logp).mean()
    loss = loss_gen + pg * (loss_pg + kl_coef * kl.mean())
    return loss, loss_gen, stats
