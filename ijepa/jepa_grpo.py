"""GRPO-style group-relative reweighting of the JEPA prediction loss.

GRPO (Group Relative Policy Optimization, Shao et al. 2024) scores a *group* of rollouts for the same prompt,
uses the group mean as the baseline instead of a learned critic, standardizes by the group std, clips, and scales each
rollout's gradient by that advantage. JEPA has no sampling or likelihood ratio, so what carries over is the weighting
scheme. The mapping used here:

    GRPO                              JEPA (this module)
    prompt                         -> one image (its visible context)
    group of G rollouts            -> that image's target tokens (scope="token", G = T*Kt ~ 140)
                                      or its T target blocks (scope="block", G = T = 4)
    reward r_i                     -> prediction error e_i, *negated*: a poorly predicted target is the one to push on
    advantage (r_i - mean) / std   -> A_i = (e_i - mean_g e) / (std_g e + eps), stop-gradient, no critic
    PPO ratio clipping             -> A_i clipped to [-c, c]: no single target can take over the batch
    advantage-weighted gradient    -> loss = sum_i w_i * e_i,  w_i = f(A_i) >= w_min,  w renormalized to mean 1
    KL to the reference policy     -> not needed as a term: the weights average to 1 within every image, so the
                                      objective stays anchored to plain I-JEPA and only redistributes emphasis.
                                      alpha ramps up from 0 (warmup), since early errors come from a random teacher.

Two weight forms: "linear" w = 1 + alpha*A (gentle, matches the advantage linearly as in GRPO) and "exp"
w ~ exp(alpha*A) (sharper, softmax-like emphasis on the worst targets). alpha = 0 reproduces the unweighted loss.

Why this is not just n3 (saliency): n3 weights a token by a fixed property of the *teacher* (how atypical it is).
This weights by the *student's current error relative to its own group*, so the emphasis moves as training goes on.

Known risk: a target can be poorly predicted because it is unpredictable (noise, texture, content truly absent from
the context). Upweighting those chases irreducible error. The clip, the w_min floor, the per-image mean-1 budget and
the warmup are there to bound that; `weight_stats` reports the effective sample size so it can be watched.

Not implemented: groups made of several *mask draws* per image (true multi-rollout groups). That needs the collator to
emit G mask sets per image and costs G x the encoder/predictor compute.
"""
import torch
import torch.nn.functional as F

SCOPES = ("off", "token", "block")
FORMS = ("linear", "exp")


def per_token_error(pred, target):
    """(M, K, D) -> (M, K) smooth-L1 averaged over channels, the same per-token loss the JEPA objective uses."""
    return F.smooth_l1_loss(pred, target, reduction="none").mean(-1)


@torch.no_grad()
def grpo_weights(err, B, T, scope="token", form="linear", alpha=1.0, clip=2.0, w_min=0.1, eps=1e-6):
    """Group-relative weights for per-token errors.

    err: (B*T, Kt) per-token prediction error, rows ordered image-major (row b*T + t is block t of image b), which is
    how the independent-prediction path lays them out. Returns (B*T, Kt) weights with mean exactly 1 per image.
    """
    e = err.detach().float()
    M, K = e.shape
    assert M == B * T, (M, B, T)
    if scope == "token":
        g = e.reshape(B, T * K)                         # group = every target token of the image
    elif scope == "block":
        g = e.reshape(B, T, K).mean(-1)                 # group = the image's T blocks, reward = block mean error
    else:
        raise ValueError(scope)
    adv = (g - g.mean(1, keepdim=True)) / (g.std(1, keepdim=True, unbiased=False) + eps)
    adv = adv.clamp(-clip, clip)
    if form == "linear":
        w = (1.0 + alpha * adv).clamp_min(w_min)
    elif form == "exp":
        w = torch.exp(alpha * adv)
    else:
        raise ValueError(form)
    w = w / w.mean(1, keepdim=True)                     # same gradient budget per image as the unweighted loss
    if scope == "block":
        w = w.unsqueeze(-1).expand(B, T, K)
    return w.reshape(M, K)


@torch.no_grad()
def weight_stats(w):
    """Effective sample size ratio (1 = uniform, -> 0 = a few targets dominate) and the largest weight."""
    w = w.float().flatten()
    ess = (w.sum() ** 2) / (w.numel() * (w ** 2).sum()).clamp_min(1e-12)
    return float(ess), float(w.max())
