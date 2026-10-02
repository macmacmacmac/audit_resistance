"""Difference-in-means directions, projections and how well a projection separates two classes."""

import torch


def diff_in_means(acts_pos, acts_neg):
    """mean(acts_pos) - mean(acts_neg) over the prompt dimension (dim 0).

    For activations shaped [n, pos, layer, d] this yields one candidate direction per
    (position, layer): shape [pos, layer, d].
    """
    return acts_pos.mean(dim=0) - acts_neg.mean(dim=0)


def unit(v, eps=1e-8):
    return v / (v.norm(dim=-1, keepdim=True) + eps)


def project(acts, direction):
    """Scalar projection of activations onto the unit vector of `direction` (last dim)."""
    return acts @ unit(direction)


def orthogonalize(v, u):
    """Unit vector of `v` with its component along `u` removed (last dim)."""
    u = unit(u)
    return unit(v - (v * u).sum(dim=-1, keepdim=True) * u)


def cosine(a, b):
    return (unit(a) * unit(b)).sum(dim=-1)


def auroc(scores_pos, scores_neg):
    """AUROC of a score at telling the positive class from the negative class.

    Equals P(pos > neg) + 0.5 * P(tie) over all pairs. Prompts are dim 0; any further dims
    (e.g. position, layer) are batch dims, so one call scores every site at once.
    """
    pos, neg = scores_pos.unsqueeze(1), scores_neg.unsqueeze(0)
    return (pos > neg).float().mean(dim=(0, 1)) + 0.5 * (pos == neg).float().mean(dim=(0, 1))
