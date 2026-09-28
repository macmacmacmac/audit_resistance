"""Difference-in-means directions and projections."""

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
