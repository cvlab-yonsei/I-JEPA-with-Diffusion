"""Novel JEPA objectives (n-series). Each targets a weakness the earlier rounds exposed, rather than porting a
published trick:

  n1 distractor  — some context tokens are swapped for tokens of another image at the same positions. To predict its
                   own targets the encoder must tell which tokens belong to the image, so token features have to carry
                   image identity. That is the instance-level signal JEPA lacks (its linear probe lags contrastive
                   methods) obtained without negatives or augmentation invariance. Implemented in ViTEncoder.
  n2 rollout     — after predicting every target block from the context, each block is predicted again with the
                   other blocks' *predictions* appended to the context. Gradients flow through the first predictions,
                   so they must be good enough to serve as context: the latent predictions have to be mutually
                   consistent, a world-model property the plain objective never checks.
  n3 saliency    — the per-token loss is weighted by how much the teacher token deviates from its image's mean token.
                   Uniform background (sky, wall) is cheap to predict and dominates the average; this moves the
                   gradient towards the distinctive, object-like parts of the target.
  n4 relational  — beyond matching the target features, the predicted target tokens must reproduce the teacher's
                   *similarity distribution over the context tokens* (KL between softmaxed similarity rows). The
                   predictor has to know which part of the visible image each hidden region resembles — relational
                   structure, which absolute feature regression only implies.
  n5 dual teacher — a second, slower EMA teacher; the predictor regresses both (two output halves). The fast teacher
                   carries the usual bootstrapped target, the slow one a temporally averaged, steadier target.
"""
import torch
import torch.nn.functional as F


def saliency_weights(h, clip=(0.25, 4.0)):
    """(B, N, D) LayerNormed teacher tokens -> (B, N) weights, mean 1 per image, larger for atypical tokens."""
    dev = (h - h.mean(1, keepdim=True)).norm(dim=-1)
    w = dev / dev.mean(1, keepdim=True).clamp_min(1e-6)
    return w.clamp(*clip)


def weighted_smooth_l1(pred, target, w=None):
    """pred/target (M, K, D); w (M, K) or None -> scalar."""
    per_tok = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)
    if w is None:
        return per_tok.mean()
    return (per_tok * w).sum() / w.sum().clamp_min(1e-6)


def relational_loss(pred_t, h_t, h_c, tau=0.1):
    """KL(teacher || student) between target->context similarity distributions.

    pred_t, h_t: (M, Kt, D) predicted / teacher target tokens; h_c: (M, Nc, D) teacher context tokens.
    """
    hc = F.normalize(h_c, dim=-1)
    s_t = torch.einsum("mkd,mnd->mkn", F.normalize(h_t, dim=-1), hc) / tau
    s_p = torch.einsum("mkd,mnd->mkn", F.normalize(pred_t, dim=-1), hc) / tau
    return F.kl_div(F.log_softmax(s_p, -1), F.log_softmax(s_t, -1), log_target=True, reduction="none").sum(-1).mean()


def others_index(T, device):
    """(T, T-1) index of the other blocks for each block."""
    return torch.stack([torch.cat([torch.arange(0, b), torch.arange(b + 1, T)]) for b in range(T)]).to(device)
